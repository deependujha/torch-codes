# Combining & Gotchas

Tensor parallelism is rarely used alone. This page puts it together with FSDP on a 2D mesh, shows what it costs, describes how TorchTitan does it today, and lists the mistakes that are easy to make.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro and the model, plan and helper from [Usage](./02-usage.md#setup-for-these-pages). Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## TP with FSDP on a 2D mesh

The usual layout: **tensor parallel inside a machine, data parallel across machines.** TP talks in the middle of every block, so it gets the fast link between the GPUs of one node. FSDP talks once per layer and can overlap that with compute, so it gets the slower link between nodes.

A [2D mesh](../02-device-mesh-and-dtensor.md#two-dimensions) says exactly that. With 4 ranks:

```text
              tp=0   tp=1
    dp=0   [   0      1   ]     <- one TP group: these two share every layer, and get the same batch
    dp=1   [   2      3   ]     <- another TP group, with another batch

    mesh["tp"]  rows:    [0, 1] and [2, 3]   tensor parallel
    mesh["dp"]  columns: [0, 2] and [1, 3]   FSDP
```

Each API gets the slice of the mesh it works along:

```python
import copy
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))  # ranks [[0, 1], [2, 3]]

torch.manual_seed(0)
model = Transformer().to(device)
all_tokens = torch.randint(0, 64, (4, 8), device=device)   # the global batch: 4 sequences
all_targets = torch.randint(0, 64, (4, 8), device=device)

# reference: the plain model on the whole batch
ref_loss = F.cross_entropy(model(all_tokens).flatten(0, 1), all_targets.flatten())
ref_loss.backward()
ref_grads = {name: p.grad.clone() for name, p in model.named_parameters()}
model.zero_grad()

model = parallelize_module(model, mesh["tp"], TP_PLAN)   # 1. tensor parallel inside each row
for block in model.blocks:                               # 2. FSDP across the rows, block by block, then the root
    fully_shard(block, mesh=mesh["dp"])
fully_shard(model, mesh=mesh["dp"])
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# data parallel: each dp position gets its own half of the batch. Both tp ranks of a row get the SAME half
i = mesh.get_local_rank("dp")
tokens, targets = all_tokens[2 * i : 2 * i + 2], all_targets[2 * i : 2 * i + 2]

loss = F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten())
loss.backward()
wrong = [n for n, p in model.named_parameters() if not torch.allclose(p.grad.full_tensor(), ref_grads[n], atol=1e-5)]
optimizer.step()

w = model.blocks[0].mlp.fc1.weight
if rank == 0:
    show(f"whole-batch loss on a single device: {ref_loss.item():.4f} | fc1.weight placements: {w.placements}")
show(f"coordinate {mesh.get_coordinate()} | my loss {loss.item():.4f} | fc1.weight on this rank {tuple(w.to_local().shape)}",
     f"of {tuple(w.shape)} | gradients that differ from single device: {wrong}")
# [rank 0] whole-batch loss on a single device: 4.3425 | fc1.weight placements: (_StridedShard(dim=0, sf=2), Shard(dim=0))
# [rank 0] coordinate (0, 0) | my loss 4.3039 | fc1.weight on this rank (32, 32) of (128, 32) | gradients that differ from single device: []
# [rank 1] coordinate (0, 1) | my loss 4.3039 | fc1.weight on this rank (32, 32) of (128, 32) | gradients that differ from single device: []
# [rank 2] coordinate (1, 0) | my loss 4.3810 | fc1.weight on this rank (32, 32) of (128, 32) | gradients that differ from single device: []
# [rank 3] coordinate (1, 1) | my loss 4.3810 | fc1.weight on this rank (32, 32) of (128, 32) | gradients that differ from single device: []
```

- **Order: TP first, then `fully_shard`, then the optimizer.** `fully_shard` is [FSDP2](../05-fsdp2/intro.md). It is applied bottom-up: each block, then the root.
- **The weight is now cut twice.** `fc1.weight` is `(128, 32)`. TP gives each rank 64 of the 128 rows, FSDP halves that again: `(32, 32)` on each rank. Its placements have two entries, one per mesh dim. `_StridedShard` is how DTensor writes "cut on dim 0 along `dp`" when `tp` cuts the same dim.
- **Data follows the `dp` coordinate.** Ranks 0 and 1 form a TP group and get the same half of the batch. Ranks 2 and 3 get the other half. That is why the loss is the same within a row and differs between rows.
- **The gradients equal the single-device gradients of the whole batch.** FSDP averages over the `dp` dim, TP adds nothing and removes nothing.

> [!NOTE]
> `parallelize_module` only takes a 1D mesh. With a bigger mesh, pass the slice: `mesh["tp"]`.

---

## What it costs

The same 4-block transformer (`dim = 1024`, 16 heads, batch 8, sequence 256), first whole on one GPU, then tensor parallel over 4. Needs GPUs:

```python
import time
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

mesh = init_device_mesh(device, (4,))


def measure(make_model):
    torch.manual_seed(0)
    model = make_model()
    tokens = torch.randint(0, 1024, (8, 256), device=device)
    local_params = sum((p.to_local() if isinstance(p.data, DTensor) else p).numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    for step in range(13):
        if step == 3:                 # the first steps warm up
            torch.cuda.synchronize()
            start = time.perf_counter()
        model.zero_grad()
        model(tokens).sum().backward()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - start) / 10 * 1000
    return local_params * 4 / 2**20, torch.cuda.max_memory_allocated() / 2**20, step_ms


def big():
    return Transformer(vocab=1024, dim=1024, n_heads=16, n_layers=4).to(device)


plain = measure(big)                                             # every rank runs the whole model on its own GPU
tp = measure(lambda: parallelize_module(big(), mesh, TP_PLAN))   # the 4 GPUs run one model together
if rank == 0:
    show(f"single GPU       weights {plain[0]:6.1f} MB | peak memory {plain[1]:7.1f} MB | step {plain[2]:6.1f} ms")
    show(f"tensor parallel  weights {tp[0]:6.1f} MB | peak memory {tp[1]:7.1f} MB | step {tp[2]:6.1f} ms")
# [rank 0] single GPU       weights  200.1 MB | peak memory   788.8 MB | step  158.1 ms
# [rank 0] tensor parallel  weights   56.1 MB | peak memory   324.5 MB | step  101.6 ms
```

| On one GPU | Whole model on that GPU | Tensor parallel over 4 |
|---|---|---|
| Weights held | 200.1 MB | 56.1 MB |
| Peak memory, forward + backward | 788.8 MB | 324.5 MB |
| Time per step | 158.1 ms | 101.6 ms |

- **Weights: close to a quarter.** Not exactly, because the embedding, the head and the norms are not in this plan and stay whole on every rank.
- **Peak memory: less than half, not a quarter.** The residual stream and the norms are still full size on every rank. [Sequence parallelism](../07-sequence-parallelism/intro.md) goes after that part.
- **Time per step: faster, but far from 4 times.** Four GPUs do the work of one step together. Each does a quarter of the big matmuls, then waits for an `all_reduce` twice per block in each direction.

What this means in practice:

- **TP is for fitting a model, not for throughput.** Four GPUs in data parallel process four batches in the time of one step. Four GPUs in tensor parallel process one batch somewhat faster.
- **It needs a fast link.** Every `all_reduce` moves a tensor of size `batch x sequence x dim`, and the block waits for it. The T4s here talk over PCIe. Large runs keep TP on NVLink, inside one node.
- **Keep the TP degree small**, at most the number of GPUs in a node (typically 2 to 8), and let data parallel use the rest.
- **Longer sequences and bigger batches make the traffic bigger**, because it is activations that travel. The weights never move.

The step times are from one run on shared cloud GPUs. Read them as a ratio, not as exact numbers.

---

## What TorchTitan does today

[TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's reference codebase for large-scale training. This is from reading its source in December 2026 (`torchtitan/models/common/linear/linear.py`, `torchtitan/config/parallelism.py`, `torchtitan/distributed/PARALLELISM_CONTEXT.md`). Nothing here was run.

- **It no longer uses `parallelize_module` for TP.** The model is built from its own `Linear` classes. `ColumnParallelLinear` and `RowParallelLinear` are subclasses of `nn.Linear` that call the collective themselves, in `forward`.
- **The same two moves as on these pages.** `ColumnParallelLinear` first makes its input `Replicate`. `RowParallelLinear` computes a `Partial` output and reduces it. The layout names are the same idea as DTensor placements, written with a separate typing package (`spmd_types`).
- **Sequence parallelism is on by default** (`enable_sequence_parallel: bool = True`). With it, the column-wise input conversion is an `all_gather` and the row-wise reduction is a `reduce_scatter`. Without it, the reduction is an `all_reduce`.
- **Several layers share one input conversion.** A helper is called once where the q, k, v projections meet. It is the same saving as [one `all_reduce` instead of three](./02-usage.md#one-all_reduce-instead-of-three).
- **TP is one axis of a bigger mesh.** The axes are `pp, dp_replicate, dp_shard, cp, tp`, and `tp` is the last one, so a TP group is made of neighbouring ranks: the GPUs of one node.
- **One setting**: `tensor_parallel_degree` (1 means off).

The API on these pages is still what the PyTorch docs and the TP tutorial teach, and it is the quickest way to add TP to an existing model.

---

## Gotchas

### Every TP rank must start the same

`parallelize_module` copies the layers **in the plan** from rank 0. Everything else (here the embedding, the norms and the head) is assumed to be identical on every rank already, and nothing checks it.

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (4,))


def ranks_agree(t):
    copies = [torch.empty_like(t) for _ in range(world_size)]
    dist.all_gather(copies, t.contiguous())
    return all(torch.allclose(copies[0], c, atol=1e-6) for c in copies)


for name, seed in (("same seed on every rank", 0), ("a different seed per rank", rank)):
    torch.manual_seed(seed)
    model = parallelize_module(Transformer().to(device), mesh, TP_PLAN)
    torch.manual_seed(0)
    tokens = torch.randint(0, 64, (2, 8), device=device)
    planned = model.blocks[0].mlp.fc2.bias.to_local()  # in the plan: copied from rank 0
    unplanned = model.embed.weight                     # not in the plan: whatever this rank initialised
    agree = (ranks_agree(planned), ranks_agree(unplanned), ranks_agree(model(tokens)))
    if rank == 0:
        show(f"{name:26s} planned weights agree: {agree[0]} | embedding agrees: {agree[1]} | output agrees: {agree[2]}")
# [rank 0] same seed on every rank    planned weights agree: True | embedding agrees: True | output agrees: True
# [rank 0] a different seed per rank  planned weights agree: True | embedding agrees: False | output agrees: False
```

With a different seed per rank the model still runs, and every rank computes a different, wrong output. Seed all TP ranks the same before building the model.

### Random operations must draw the same numbers

The same holds during training for anything random that runs on a replicated tensor, such as dropout between two pairs:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))


class TwoMLPs(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.mlp1 = MLP(dim)
        self.drop = nn.Dropout(0.5)   # works on the replicated tensor between the two pairs
        self.mlp2 = MLP(dim)

    def forward(self, x):
        return self.mlp2(self.drop(self.mlp1(x)))


def ranks_agree(t):
    copies = [torch.empty_like(t) for _ in range(world_size)]
    dist.all_gather(copies, t.contiguous())
    return all(torch.allclose(copies[0], c, atol=1e-6) for c in copies)


for name, offset in (("same seed on every rank", 0), ("a different seed per rank", rank)):
    torch.manual_seed(0)
    model = TwoMLPs().to(device)
    x = torch.randn(2, 8, device=device)
    model = parallelize_module(model, mesh, {"mlp*.fc1": ColwiseParallel(), "mlp*.fc2": RowwiseParallel()})
    torch.manual_seed(100 + offset)   # the seed in effect when dropout draws its mask
    out = model(x)
    out.sum().backward()
    bias_grad = model.mlp1.fc2.bias.grad.to_local()   # fc2.bias is replicated: every rank must get the same gradient
    agree = (ranks_agree(out), ranks_agree(bias_grad))
    if rank == 0:
        show(f"{name:26s} output agrees: {agree[0]} | gradient of the replicated bias agrees: {agree[1]}")
# [rank 0] same seed on every rank    output agrees: True | gradient of the replicated bias agrees: True
# [rank 0] a different seed per rank  output agrees: True | gradient of the replicated bias agrees: False
```

This one is harder to see. The **outputs agree** even with different seeds, because the `all_reduce` after the next pair hands every rank the same sum. But each rank dropped different units, so in backward each rank computes a different gradient for a parameter that is supposed to be identical everywhere. The copies drift apart, silently.

The rule for seeds is the opposite of data parallel: TP ranks of one group need **the same** seed.

### Build the optimizer after `parallelize_module`

The parameters in the plan are replaced by new objects. An optimizer built earlier still holds the old ones:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer().to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)

optimizer = torch.optim.SGD(model.parameters(), lr=1.0)   # WRONG: built before parallelize_module
model = parallelize_module(model, mesh, TP_PLAN)

fc1_before = model.blocks[0].mlp.fc1.weight.full_tensor().clone()   # in the plan
norm_before = model.norm.weight.detach().clone()                    # not in the plan
model(tokens).sum().backward()
optimizer.step()

fc1_changed = not torch.equal(fc1_before, model.blocks[0].mlp.fc1.weight.full_tensor())
if rank == 0:
    show("fc1.weight updated:", fc1_changed, "| norm.weight updated:", not torch.equal(norm_before, model.norm.weight))
# [rank 0] fc1.weight updated: False | norm.weight updated: True
```

No error. The layers in the plan simply never change, and the rest of the model trains.

### Mixed parameters and the default optimizer

After `parallelize_module` a model usually has both DTensor parameters (in the plan) and plain ones (not in the plan). On a GPU the optimizers default to an implementation that updates many parameters in one call, and that call refuses a mixed list:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

mesh = init_device_mesh(device, (4,))


def one_step(make_optimizer):
    torch.manual_seed(0)
    model = parallelize_module(Transformer().to(device), mesh, TP_PLAN)
    optimizer = make_optimizer(model)
    model(torch.randint(0, 64, (2, 8), device=device)).sum().backward()
    try:
        optimizer.step()
        return "ok"
    except RuntimeError as e:
        return f"RuntimeError: {e}"


def two_groups(model):
    sharded = [p for p in model.parameters() if isinstance(p.data, DTensor)]
    plain = [p for p in model.parameters() if not isinstance(p.data, DTensor)]
    return torch.optim.AdamW([{"params": sharded}, {"params": plain}], lr=1e-3)


results = {
    "default": one_step(lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3)),
    "foreach=False": one_step(lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, foreach=False)),
    "two param groups": one_step(two_groups),
}
if rank == 0:
    for name, result in results.items():
        show(f"{name:17s} {result}")
# [rank 0] default           RuntimeError: aten._foreach_mul_.Scalar got mixed torch.Tensor and DTensor, need to convert all torch.Tensor to DTensor before calling distributed operators!
# [rank 0] foreach=False     ok
# [rank 0] two param groups  ok
```

Either fix works. On CPU the default already loops over the parameters one by one, so the problem only shows up on GPU. When every parameter is a DTensor, as after `fully_shard`, there is nothing to fix.

### Heads and hidden size must divide

The cut has to fall between heads:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer(dim=48, n_heads=6).to(device)   # 6 heads of 8 dims, over 4 ranks: 1.5 heads each
model = parallelize_module(model, mesh, TP_PLAN)
tokens = torch.randint(0, 64, (2, 8), device=device)
try:
    model(tokens)
except RuntimeError as e:
    if rank == 0:
        show("wq output on this rank:", tuple(model.blocks[0].attn.wq.weight.to_local().shape)[0], "features | RuntimeError:", e)
# [rank 0] wq output on this rank: 12 features | RuntimeError: shape '[2, 8, -1, 8]' is invalid for input of size 192
```

48 features over 4 ranks is 12 per rank, which is one and a half heads of 8. Keep `n_heads` a multiple of the TP degree. For the MLP, the hidden size should be a multiple too, or the slices have different sizes.

### A typo in the plan only warns

```python
import warnings
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))
model = Transformer().to(device)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model = parallelize_module(model, mesh, {"blocks.*.mlp.fc_1": ColwiseParallel()})   # typo: fc_1

if rank == 0:
    show("warning:", str(caught[0].message).split(" in module")[0])
    show("fc1.weight is now a", type(model.blocks[0].mlp.fc1.weight.data).__name__)
# [rank 0] warning: Parallelize plan key 'fc_1' could not be resolved: no submodule matching token 'fc_1'
# [rank 0] fc1.weight is now a Tensor
```

The layer is left alone and stays a plain, full-size tensor on every rank. The model still runs and still gives the right result, with no saving. Check the parameter types after `parallelize_module`.

### More

- **"Column-wise" is the output, "row-wise" is the input.** The names do not match the dims of `nn.Linear.weight`. See [the warning](./01-how-it-works.md#the-pair-column-wise-then-row-wise).
- **All TP ranks of a group get the same batch.** Feeding each rank its own batch, as in data parallel, gives garbage without an error.
- **`input_layouts` is a claim, not a check.** A plain tensor has no layout. The style believes what you say it is.
- **Shape code between the two layers sees a slice.** Write it so it does not assume the full feature size, or keep DTensors. See [Usage](./02-usage.md#shape-code-between-the-two-layers).
- **Only `nn.Linear` and `nn.Embedding` can be cut.** Anything else raises `NotImplementedError: ColwiseParallel currently only support nn.Linear and nn.Embedding!`
- **The output of a parallelized layer may be an `AsyncCollectiveTensor`.** It is a `torch.Tensor` whose values arrive when first used. Code that tests `type(x) is torch.Tensor` breaks; `isinstance` is fine.
- **Calling the model is a collective.** Every rank of the TP group must call it. A forward inside `if rank == 0:` hangs.
- **`state_dict()` holds DTensors.** See [Saving and loading](./02-usage.md#saving-and-loading).
- **TP does not shrink the activations between the pairs.** That is what [sequence parallelism](../07-sequence-parallelism/intro.md) is for.
- **The API is still marked experimental** and changes between releases. These pages are checked on torch 2.15.

---

## References

- [Tensor Parallelism API (2.15)](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html)
- [Large Scale Transformer model training with Tensor Parallel](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html), the PyTorch tutorial
- [Megatron-LM paper](https://arxiv.org/abs/1909.08053), where this way of splitting the layers comes from
- [TorchTitan](https://github.com/pytorch/torchtitan)
