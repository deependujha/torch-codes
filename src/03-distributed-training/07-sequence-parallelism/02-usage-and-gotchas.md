# Usage & Gotchas

In PyTorch, sequence parallelism is not a separate API. It is the [tensor parallel plan](../06-tensor-parallelism/02-usage.md) with different **layouts**: norms get the `SequenceParallel` style, row-wise layers hand out `Shard(1)` instead of `Replicate`, and the modules that need the whole sequence gather it at their door.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro, and the `Transformer` model, `TP_PLAN` and the `calls` helper from the [TP usage page](../06-tensor-parallelism/02-usage.md#setup-for-these-pages). Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## The plan

For the `Transformer` of the TP pages. Activations are `(batch, sequence, dim)`, so the sequence is dim 1.

```python
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, PrepareModuleInput, RowwiseParallel, SequenceParallel

SP_PLAN = {
    # the embedding hands out the sequence in pieces: (B, T, D) -> (B, T/4, D) on each rank
    "embed": RowwiseParallel(input_layouts=Replicate(), output_layouts=Shard(1)),
    # attention half
    "blocks.*.attn_norm": SequenceParallel(),                    # works on its piece of the sequence
    "blocks.*.attn": PrepareModuleInput(                         # all_gather: attention needs every token
        input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)),
    "blocks.*.attn.wq": ColwiseParallel(),
    "blocks.*.attn.wk": ColwiseParallel(),
    "blocks.*.attn.wv": ColwiseParallel(),
    "blocks.*.attn.wo": RowwiseParallel(output_layouts=Shard(1)),  # reduce_scatter instead of all_reduce
    # MLP half
    "blocks.*.mlp_norm": SequenceParallel(),
    "blocks.*.mlp": PrepareModuleInput(input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(output_layouts=Shard(1)),
    # the end of the model: gather the sequence back for the output head
    "norm": SequenceParallel(),
    "head": ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate()),
}
```

Entry by entry, compared with the plain TP plan:

| Entry | Style | What it does | Collective |
|---|---|---|---|
| `embed` | `RowwiseParallel(..., output_layouts=Shard(1))` | The lookup gives shares. Keep only this rank's tokens | `reduce_scatter` (was `all_reduce`) |
| `attn_norm`, `mlp_norm`, `norm` | `SequenceParallel()` | Run the norm on this rank's tokens. Its weight is marked as replicated | none |
| `attn`, `mlp` | `PrepareModuleInput(Shard(1) -> Replicate)` | At the door of the module: put the whole sequence together | `all_gather` (new) |
| `wq`, `wk`, `wv`, `fc1` | `ColwiseParallel()` | Unchanged | none |
| `wo`, `fc2` | `RowwiseParallel(output_layouts=Shard(1))` | Add the shares, keep only this rank's tokens | `reduce_scatter` (was `all_reduce`) |
| `head` | `ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate())` | Gather the sequence, compute the logits, gather the vocabulary | 2 `all_gather` |

Three things to notice:

- **Layouts must chain.** Every module hands plain tensors to the next one, and a plain tensor does not know its layout. Each entry states what it receives (`input_layouts`) and that has to be what the previous module really produced. Here everything between the pairs is `Shard(1)`.
- **The model's code does not change**, and neither does the way it is called: whole token ids go in, whole logits come out. The cutting is all inside.
- **Every parameter is a DTensor now**, the norms included. So the default optimizer works on GPU, unlike with the [plain TP plan](../06-tensor-parallelism/03-combining-and-gotchas.md#mixed-parameters-and-the-default-optimizer).

`SequenceParallel` takes two arguments:

| Argument | Default | Meaning |
|---|---|---|
| `sequence_dim` | `1` | which dim of the activations is the sequence |
| `use_local_output` | `False` | return a DTensor (`False`) or a plain tensor |

It supports `nn.LayerNorm`, `nn.Dropout` and RMSNorm written in Python.

---

## Check it against a single device

```python
import copy
from collections import Counter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module

mesh = init_device_mesh(device, (4,))

torch.manual_seed(0)
model = Transformer(vocab=64, dim=32, n_heads=4, n_layers=2).to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)
targets = torch.randint(0, 64, (2, 8), device=device)

# reference: the plain model on one device
ref_loss = F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten())
ref_loss.backward()
ref_grads = {name: p.grad.clone() for name, p in model.named_parameters()}
model.zero_grad()

sp_model = parallelize_module(copy.deepcopy(model), mesh, SP_PLAN)
optimizer = torch.optim.AdamW(sp_model.parameters(), lr=1e-3)

calls.clear()
logits = sp_model(tokens)   # tokens go in whole, logits come out whole: the sharding is all inside
loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
forward_calls = dict(Counter(calls))
calls.clear()
loss.backward()
backward_calls = dict(Counter(calls))

wrong = [n for n, p in sp_model.named_parameters() if not torch.allclose(p.grad.full_tensor(), ref_grads[n], atol=1e-5)]
optimizer.step()

if rank == 0:
    show(f"logits {tuple(logits.shape)} | loss {loss.item():.5f} (single device {ref_loss.item():.5f}) | gradients that differ: {wrong}")
    show("forward:", forward_calls, "| backward:", backward_calls)
# [rank 0] logits (2, 8, 64) | loss 4.30393 (single device 4.30393) | gradients that differ: []
# [rank 0] forward: {'reduce_scatter': 5, 'all_gather': 6} | backward: {'reduce_scatter': 5, 'all_gather': 5}
```

- **Same loss, same gradients** as the plain model.
- **Forward: 5 `reduce_scatter`, 6 `all_gather`.** One `reduce_scatter` for the embedding and one per pair (4). One `all_gather` per pair (4) and two for the head.
- **Backward: 5 and 5.** The mirror image: every forward `reduce_scatter` comes back as an `all_gather`, and every forward `all_gather` as a `reduce_scatter`. One is missing: the last `all_gather` of the head, the one that makes the logits whole. Its gradient arrives whole on every rank, so each rank just keeps its slice.

---

## What it costs

The measurement behind the table on the [previous page](./01-how-it-works.md#what-it-saves). Needs GPUs:

```python
import time
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import parallelize_module

mesh = init_device_mesh(device, (4,))
# tensor parallel with the embedding and the head in the plan too, so that the only difference to SP_PLAN is the layouts
TP_FULL_PLAN = {**TP_PLAN, "embed": RowwiseParallel(input_layouts=Replicate()), "head": ColwiseParallel(output_layouts=Replicate())}


def measure(plan):
    torch.manual_seed(0)
    model = Transformer(vocab=1024, dim=1024, n_heads=16, n_layers=4).to(device)
    if plan is not None:
        model = parallelize_module(model, mesh, plan)
    tokens = torch.randint(0, 1024, (8, 256), device=device)
    local_params = sum((p.to_local() if isinstance(p.data, DTensor) else p).numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    for step in range(13):
        if step == 3:   # the first steps warm up
            torch.cuda.synchronize()
            start = time.perf_counter()
        model.zero_grad()
        model(tokens).sum().backward()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - start) / 10 * 1000
    return local_params * 4 / 2**20, torch.cuda.max_memory_allocated() / 2**20, step_ms


results = {"single GPU": measure(None), "tensor parallel": measure(TP_FULL_PLAN), "+ sequence parallel": measure(SP_PLAN)}
if rank == 0:
    for name, (weights, peak, step_ms) in results.items():
        show(f"{name:20s} weights {weights:6.1f} MB | peak memory {peak:7.1f} MB | step {step_ms:6.1f} ms")
# [rank 0] single GPU           weights  200.1 MB | peak memory   788.8 MB | step  158.5 ms
# [rank 0] tensor parallel      weights   50.1 MB | peak memory   311.4 MB | step  104.7 ms
# [rank 0] + sequence parallel  weights   50.1 MB | peak memory   265.3 MB | step   87.1 ms
```

The step times are from one run on shared cloud GPUs connected by PCIe. Read them as a rough ratio.

---

## Training with it

Everything from the [TP training loop](../06-tensor-parallelism/02-usage.md#a-training-loop) holds: the same seed on every TP rank, `parallelize_module` before the optimizer, the same batch on every TP rank. Combining with FSDP on a 2D mesh works the same way too: pass `mesh["tp"]` to `parallelize_module` with this plan, then `fully_shard` with `mesh["dp"]`. See [TP with FSDP](../06-tensor-parallelism/03-combining-and-gotchas.md#tp-with-fsdp-on-a-2d-mesh).

TorchTitan turns sequence parallelism on by default whenever tensor parallelism is used (`enable_sequence_parallel: bool = True` in its config, read in December 2026).

---

## Gotchas

### A wrong layout claim changes the shape, silently

Leave out `output_layouts=Shard(1)` on the embedding. It now returns the whole sequence, but the norm after it still believes it gets one quarter:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer().to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)

plan = dict(SP_PLAN)
plan["embed"] = RowwiseParallel(input_layouts=Replicate())   # forgot output_layouts=Shard(1): the embedding returns the WHOLE sequence
model = parallelize_module(model, mesh, plan)

out = model(tokens)
if rank == 0:
    show("tokens", tuple(tokens.shape), "-> logits", tuple(out.shape))
# [rank 0] tokens (2, 8) -> logits (2, 32, 64)
```

No error. Every rank's full sequence was taken for a quarter of a sequence four times as long, and the model happily produced logits for 32 positions instead of 8. Here the loss would fail on the shape. In a model that reduces over the sequence it would not.

When you change one entry of the plan, check its neighbours: what a module gives out must be what the next one says it receives.

### The sequence length must be a multiple of the TP degree

With 4 ranks, a sequence of 8 gives 2 tokens each. Lengths that do not divide fail: with this plan, sequences of 6 and of 10 tokens both crashed (checked with 4 CPU processes).

The cause is the plain tensors between the modules. When a style wraps a local tensor as "my piece of a `Shard(1)` tensor", it has to guess the full length, and it assumes every rank's piece is as long as its own. With pieces of 3, 3, 3 and 1 tokens the ranks disagree about the full shape.

Pad or crop the sequence to a multiple of the TP degree.

### More

- **Code between the pairs sees a part of the sequence.** Anything there that depends on the position of a token or looks across tokens (adding positional embeddings, a mask, a mean over the sequence) must not treat the local tensor as the whole sequence. Rank `r` holds tokens `r * T/N` to `(r + 1) * T/N`. Do such things before the sequence is cut, or inside a module that gathers its input.
- **Norm weights are only marked as replicated, not synchronized.** `SequenceParallel` wraps each rank's own norm weights as a replicated DTensor without sending anything. Identical on every rank after the default init (ones and zeros). With a custom init, seed every TP rank the same, as for [TP](../06-tensor-parallelism/03-combining-and-gotchas.md#every-tp-rank-must-start-the-same).
- **It needs tensor parallelism.** There is no sequence parallelism on its own in this API: the `all_gather` and `reduce_scatter` run over the TP mesh.
- **It does not make attention cheaper.** Attention still runs on the full sequence on every rank. For sequences so long that attention itself does not fit, see [context parallelism](../08-context-parallelism/intro.md).
- **Everything in the [TP gotchas](../06-tensor-parallelism/03-combining-and-gotchas.md#gotchas) still applies**: seeds, optimizer order, heads that divide, plan typos.

### When it is worth it

- Whenever you use TP on a transformer, by default. It moves the same data as TP alone and holds less.
- It matters most with long sequences, large batches and a high TP degree, because the copies it removes grow with all three.
- It matters little when the weights dominate the memory and the activations are small.

---

## References

- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198): the paper that introduced sequence parallelism
- [Large Scale Transformer model training with Tensor Parallel](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html): the PyTorch tutorial, with the same kind of plan
- [Tensor Parallelism API (2.15)](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html): `SequenceParallel`
