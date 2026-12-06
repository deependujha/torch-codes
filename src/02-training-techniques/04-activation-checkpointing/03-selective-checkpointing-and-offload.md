# Selective Checkpointing & Offload

[Plain activation checkpointing](./01-how-it-works.md) recomputes **everything** inside a block. Two refinements give back some of the lost time or save even more memory:

- **Selective activation checkpointing (SAC)**: inside a checkpointed block, keep the outputs of a few chosen ops and recompute only the rest.
- **Offload**: keep a tensor, but in CPU memory instead of GPU memory, and copy it back when backward needs it.

```python
import functools
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

ops_to_save = [torch.ops.aten.addmm.default]  # keep the output of every Linear, recompute the rest
context_fn = functools.partial(create_selective_checkpoint_contexts, ops_to_save)

x = checkpoint(block, x, use_reentrant=False, context_fn=context_fn)
```

Read [How It Works](./01-how-it-works.md) and [API & Usage](./02-api-and-usage.md) first. This page reuses `DeepNet`, `deep`, `xb` and `saved_mb` from the API page.

---

## Why

Plain checkpointing treats every op in the block the same. But ops differ a lot in two ways:

- how **expensive** they are to compute again (a matmul or attention vs. an activation function or a norm),
- how **big** their output is.

For each tensor inside a block there are now three choices:

| Choice | GPU memory | Extra time | Good for |
|---|---|---|---|
| **Save** it | its full size | none | expensive to compute, small or medium output |
| **Recompute** it | none | the op runs twice | cheap to compute, big output |
| **Offload** it to CPU | none | two copies (to CPU and back) | expensive to compute, big, and the copy link is fast |

Picking one of the three per op (or per region of code) is called the **policy**.

```text
           expensive to recompute
                    |
     SAVE           |        OFFLOAD (or SAVE if it fits)
     (small output) |        (big output)
 -------------------+--------------------- big output
     either         |        RECOMPUTE
                    |
             cheap to recompute
```

---

## The policy API

Selective checkpointing plugs into `checkpoint` through `context_fn`, and only works with `use_reentrant=False`.

| Name | What it is |
|---|---|
| `create_selective_checkpoint_contexts(policy_fn_or_list)` | Builds the two context managers `checkpoint` expects in `context_fn`. Takes a list of ops or a policy function. |
| `CheckpointPolicy` | The enum a policy function returns for each op. |
| `SelectiveCheckpointContext` | Passed to the policy function. `ctx.op_output` is the output of the op being decided. |

`CheckpointPolicy` values:

| Value | The op's output is |
|---|---|
| `MUST_SAVE`, `PREFER_SAVE` | kept during forward, not recomputed |
| `MUST_RECOMPUTE`, `PREFER_RECOMPUTE` | not kept, recomputed during backward |
| `MUST_CPU_OFFLOAD`, `PREFER_CPU_OFFLOAD` | kept, moved to CPU during forward, moved back during backward |

`PREFER_*` may be overridden by other parts of PyTorch (`torch.compile`, and ops with side effects that must not run twice). `MUST_*` may not.

### Which ops does a block run?

The policy is decided per **ATen op**, the low-level ops that modules are made of. `nn.Linear` is `aten.addmm`, for example. To see what a block runs, use a policy function that only looks:

```python
import collections
import functools

from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

block = deep.blocks[0]
h0 = deep.stem(xb).detach()
seen = collections.Counter()


def spy(ctx, op, *args, **kwargs):
    out = ctx.op_output
    out = out[0] if isinstance(out, tuple) else out  # some ops (layer norm) return several tensors
    seen[f"{op}  {tuple(out.shape)}"] += 1
    return CheckpointPolicy.PREFER_RECOMPUTE


context_fn = functools.partial(create_selective_checkpoint_contexts, spy)
out = checkpoint(block, h0, use_reentrant=False, context_fn=context_fn)
out.sum().backward()

for name, count in seen.items():
    print(count, name)
# 1 aten.native_layer_norm.default  (4096, 256)
# 1 aten.t.default  (256, 1024)
# 1 aten.addmm.default  (4096, 1024)
# 1 aten.gelu.default  (4096, 1024)
# 1 aten.t.default  (1024, 256)
# 1 aten.addmm.default  (4096, 256)
# 1 aten.add.Tensor  (4096, 256)
```

- These are the names to use in a policy: `torch.ops.aten.addmm.default`, `torch.ops.aten.gelu.default`, ...
- Each op is counted **once**, although the block ran twice. The policy function is only called during the forward pass. The recomputation looks the decisions up.
- A policy that always returns `PREFER_RECOMPUTE` is the same as plain checkpointing.

### A list of ops

The short form. Ops in the list are `MUST_SAVE`, everything else is `PREFER_RECOMPUTE`.

```python
ops_to_save = [torch.ops.aten.addmm.default]
save_linears = functools.partial(create_selective_checkpoint_contexts, ops_to_save)


def forward_sac(context_fn):
    h = h0
    for blk in deep.blocks:
        h = checkpoint(blk, h, use_reentrant=False, context_fn=context_fn)
    return h.sum()


deep.zero_grad()
forward_sac(save_linears).backward()
sac_grad = deep.blocks[0].fc1.weight.grad.clone()

deep.zero_grad()
h = h0
for blk in deep.blocks:
    h = blk(h)
h.sum().backward()
print(torch.equal(sac_grad, deep.blocks[0].fc1.weight.grad))  # True   same gradients as no checkpointing
```

### A policy function

For decisions that depend on more than the op type. It receives the context, the op, and the op's arguments, and returns a `CheckpointPolicy`. Here: keep only the output of the wide `Linear` (`fc1`), not the narrow one.

```python
def save_fc1(ctx, op, *args, **kwargs):
    if op is torch.ops.aten.addmm.default and ctx.op_output.shape[-1] == 1024:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


save_fc1_ctx = functools.partial(create_selective_checkpoint_contexts, save_fc1)
loss = forward_sac(save_fc1_ctx)
loss.backward()
```

### What each choice buys

`DeepNet` from the [API page](./02-api-and-usage.md#a-model-with-a-switch), 12 blocks, batch of 4096. Per block: the `fc1` output and the `gelu` output are 16 MB each, the `fc2` output is 4 MB. Process memory, each row in a fresh process, CPU. Step times are from one run and vary by a few percent between runs (full checkpointing measured 1.15x in [What it costs](./01-how-it-works.md#what-it-costs)).

| Policy | Peak memory | Step time | Verdict |
|---|---|---|---|
| No checkpointing | 497 MB | 1.00x | |
| Full checkpointing | 100 MB | 1.17x | |
| Save `fc1` output | 276 MB | 1.07x | **good**: the big matmul is not run again |
| Save both `Linear` outputs | 324 MB | 1.08x | no better than the row above, more memory |
| Save `gelu` output | 276 MB | 1.18x | **bad**: 16 MB per block to skip a cheap op |
| Save `fc2` output | 148 MB | 1.21x | **bad**: memory spent, nothing gained |

What the table teaches:

- **Save what is expensive, recompute what is cheap.** Saving the `fc1` output gets back more than half of the lost time. Saving the `gelu` output costs the same memory and gets back nothing.
- **Saving the last op of a block gains nothing.** `fc2` is at the end of the block and nothing after it needs its output, so [early stop](./02-api-and-usage.md#early-stop) already skipped it. Saving it only costs memory.
- **Selective checkpointing sits between "nothing" and "full".** It is the tool for "full checkpointing fits with room to spare, I want some speed back".

> [!WARNING]
> `saved_mb` from the API page does **not** see tensors that SAC saves: they are held in a cache outside the autograd graph, so it would report the same number for every row above. Measure SAC with real memory: `torch.cuda.max_memory_allocated()` on GPU.

> [!NOTE]
> Returning `PREFER_SAVE` for every op is **not** the same as no checkpointing. It keeps the output of every op, including ones autograd would never have saved, so it can use more memory than not checkpointing at all.

---

## Moving activations to CPU

Recomputing is one way to not hold a tensor on the GPU. The other is to hold it somewhere else. This pays off when CPU memory is plentiful and the CPU-GPU link is fast.

All of this runs on a CPU-only machine too (the "copy" does nothing there). The memory effect needs a GPU and was not measured here.

### `save_on_cpu`

`torch.autograd.graph.save_on_cpu` is a context manager: every tensor autograd saves inside it goes to CPU memory, and comes back when backward needs it. It has nothing to do with checkpointing by itself, but the two combine well: with every block checkpointed, the only tensors left to save are the **block inputs**. So this moves the block inputs to CPU:

```python
deep.use_checkpoint = True
deep.zero_grad()

with torch.autograd.graph.save_on_cpu(pin_memory=True):
    loss = loss_fn(deep(xb), yb)
loss.backward()  # outside the block: the tensors are copied back as backward reaches them
```

- `pin_memory=True` makes the copies faster on a GPU machine.
- Only the forward pass has to be inside the `with` block.
- What is left on the GPU: the weights, and one block's activations at a time during backward.

`save_on_cpu` is one use of `torch.autograd.graph.saved_tensors_hooks(pack, unpack)`, the hook that the `saved_mb` helper also uses. `pack` is called when a tensor is saved and returns whatever should be stored instead. `unpack` turns that back into the tensor. Writing your own pair gives you control over **which** tensors move and when.

### Offload policies

Inside selective checkpointing, an op's output can be sent to CPU with the `*_CPU_OFFLOAD` policies:

```python
def offload_fc1(ctx, op, *args, **kwargs):
    if op is torch.ops.aten.addmm.default and ctx.op_output.shape[-1] == 1024:
        return CheckpointPolicy.MUST_CPU_OFFLOAD
    return CheckpointPolicy.PREFER_RECOMPUTE


offload_ctx = functools.partial(create_selective_checkpoint_contexts, offload_fc1)
deep.zero_grad()
forward_sac(offload_ctx).backward()
print(torch.equal(sac_grad, deep.blocks[0].fc1.weight.grad))  # True
```

This keeps the speed of "save `fc1` output" (no second matmul) without its GPU memory.

### `save_on_cpu` around selective checkpointing

Tensors that SAC saves are **not** seen by a surrounding `save_on_cpu` today, because they live outside the autograd graph. A future release will change that, so PyTorch emits a `FutureWarning` when the two are combined. Choose explicitly:

```python
with torch.autograd.graph.save_on_cpu():
    h = checkpoint(block, h0, use_reentrant=False, context_fn=save_fc1_ctx, respect_saved_tensors_hooks=True)
h.sum().backward()
```

| `respect_saved_tensors_hooks` | SAC-saved tensors |
|---|---|
| `None` (default) | stay on the GPU, with a `FutureWarning` |
| `False` | stay on the GPU, no warning |
| `True` | go through the hook, so `save_on_cpu` moves them too |

---

## Regions instead of ops: `torch_remat`

Deciding per ATen op has limits:

- The same op type appears in many places. "Save every `addmm`" cannot tell the attention projection from the feed-forward one. The shape test in `save_fc1` above is a workaround.
- The policy runs for every single op in eager mode, which adds overhead.
- It caches every output of a selected op, even ones only needed for a moment.

The PyTorch docs point to a separate package for this: [`torch_remat`](https://github.com/meta-pytorch/remat). There you mark **named regions of code** in the model and the policy refers to the names. Not installed or run here. The shape of it, from the TorchTitan docs:

```python
import torch_remat as remat

out = remat.region(self.inner_attention, "attention.inner_attention", recompute=...)(q, k, v)
```

Without an enclosing `remat.checkpoint`, a region does nothing. It also has a trace that prints, for a real forward pass, which regions were saved and which were recomputed.

---

## How it is used in practice

### TorchTitan

[TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's reference codebase for large LLM pre-training. Its design shows what "used effectively" looks like (from its [`ACTIVATION_REMAT.md`](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/ACTIVATION_REMAT.md), read in December 2026):

- **The unit is the transformer block.** Every block is one checkpointed region, exactly like `DeepNet` on the API page.
- **The model names regions, the config picks them.** Model code wraps each meaningful piece in a named region (`attention.inner_attention`, `feed_forward.w13.linear`, ...). The training config lists which names to save, with wildcards:

  ```python
  ActivationRematConfig(
      save_regions=["*"],
      recompute_regions=["moe.routed_experts.w13.grouped_mm"],
  )
  ```

- **Tune from the "no checkpointing" side.** Its advice: start from saving everything, and move the few biggest regions to "recompute" until the model fits the memory budget. This costs the least time for the memory you need.
- **Three presets**: recompute everything (full), a default that saves every named region except the one that dominates memory in a mixture-of-experts model (the routed-expert projection, whose activations grow with the number of experts per token), or your own list.
- **Per-block overrides.** A uniform policy pays the same price in every block. If recomputing one region in two blocks is enough to fit, an override does only that.
- **It moved from ops to regions.** TorchTitan used to have an op-level selective policy like the one on this page. It was removed in favour of named regions.
- **Communication counts as "expensive".** In distributed training a region may contain an all-gather or all-to-all between GPUs. Recomputing it means doing the communication again, so those regions are usually saved.
- **Side effects are fenced off.** Routing decisions, statistics and auxiliary losses are computed in regions that are always saved, so the recomputation cannot change or double-count them. All its policies run with `preserve_rng_state=False`, which is safe only because its blocks have no dropout.

### A 1T-parameter model: Domyn

[Domyn's write-up](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch) describes preparing to train a 951.9B-parameter mixture-of-experts model (74 layers, hidden size 6,144) with TorchTitan on 384 NVIDIA GH200 chips. The steps they took are the ladder from this page:

| Step | Sequence length | Throughput per GPU |
|---|---|---|
| Baseline (already using activation checkpointing) | 8,192 (12,288 ran out of memory) | 1x |
| Keep activations only at layer boundaries, recompute everything inside a layer | 32,768 | 370 tokens/s, 4x the baseline |
| Also move the boundary activations to CPU memory | 49,152 | 508 tokens/s |

What to take from it:

- **Recomputation was free for them.** Their GPUs spent most of each step waiting for weights to arrive over the network (in the baseline: 14.3 s of compute in an 83.6 s step). In their words: "the GPU was idle for most of the step, so the added compute did not lengthen the step". The extra forward pass filled time that was being wasted.
- **The memory was spent on longer sequences**, which gave each GPU more compute per byte communicated. Throughput went **up** 4x with full recomputation. This is the "spend the saved memory" point from [Using it well](./02-api-and-usage.md#using-it-well).
- **Then the block inputs themselves became the problem.** At 65,536 tokens they alone are

  \\[ 74 \text{ layers} \times 65{,}536 \text{ tokens} \times 6{,}144 \times 2 \text{ bytes} \approx 55 \text{ GiB per GPU} \\]

  which is the \\( N \cdot a \\) term from the [cost table](./01-how-it-works.md#what-it-costs). Recomputation cannot remove it: these are the tensors the recomputation starts from.
- **So they offloaded them.** Each layer's boundary activation is copied to CPU memory after the forward pass and copied back just before that layer is recomputed during backward. On GH200 the CPU-GPU link is 900 GB/s, which is what makes this cheap. A setting controls the share of layers that offload (they used 0.86), trading GPU memory against CPU memory.
- They contributed the hooks for this to TorchTitan. They are saved-tensor hooks, the same mechanism as `save_on_cpu` above.

### Poolside

The [Laguna XS.2 / M.1 announcement](https://poolside.ai/blog/introducing-laguna-xs2-m1) and its technical companion, [A Deeper Dive](https://poolside.ai/blog/laguna-a-deeper-dive), describe large mixture-of-experts models (225B and 33B parameters) trained on an internal codebase they call Titan. Neither post says anything about activation checkpointing or recomputation (checked in December 2026), so there is nothing to take from them on this topic.

---

## Choosing a setup

Go down the list and stop at the first one that fits.

1. **It fits without checkpointing.** Do nothing.
2. **Not quite.** Turn on [mixed precision](../01-mixed-precision.md) first.
3. **Still not.** Checkpoint every block (full recomputation). Simple, exact, about one extra forward pass.
4. **It fits now, with memory to spare.** Buy speed back: save the expensive ops (matmuls, attention, anything that communicates between GPUs), keep recomputing the cheap big ones (activation functions, norms).
5. **Even full checkpointing does not fit**, because the block inputs are too much. Offload the block inputs to CPU, if the CPU has the memory and the link is fast.
6. **Still not.** The activations are not the problem any more. Look at the weights, gradients and optimizer state.

Always measure both peak memory and step time for the batch size and sequence length you will really train with. The right policy depends on the model and the hardware.

---

## Gotchas

- **Every [gotcha of plain checkpointing](./02-api-and-usage.md#gotchas) still applies**: side effects run twice, BatchNorm, dropout and `preserve_rng_state`.
- **Only with `use_reentrant=False`.** `context_fn` is not supported by the reentrant version.
- **Do not modify a saved tensor in place.** SAC raises an error if a tensor it cached is mutated, to protect the gradients. `create_selective_checkpoint_contexts(..., allow_cache_entry_mutation=True)` turns the check off. Only do that if you know the mutation is harmless.
- **`PREFER_RECOMPUTE` is not always obeyed.** Ops registered as having side effects are saved anyway, so they do not run twice. Use `MUST_RECOMPUTE` to force it.
- **Offload is not free.** It needs CPU memory (pinned memory for speed), and each tensor is copied twice per step. On an ordinary PCIe link this can cost more time than recomputing.
- **An op-level policy is fragile.** It depends on which ATen ops a module happens to use, and that can change between PyTorch versions or under `torch.compile`. Check with the `spy` policy after upgrading.

---

## References

- [`torch.utils.checkpoint` documentation (2.15)](https://docs.pytorch.org/docs/2.15/checkpoint.html): `CheckpointPolicy`, `create_selective_checkpoint_contexts`
- [`torch_remat`](https://github.com/meta-pytorch/remat): region-based policies
- TorchTitan: [activation rematerialization](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/ACTIVATION_REMAT.md), [activation offloading](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/ACTIVATION_OFFLOAD.md)
- [Domyn: training a 1T MoE on EU public infrastructure with PyTorch](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch)
