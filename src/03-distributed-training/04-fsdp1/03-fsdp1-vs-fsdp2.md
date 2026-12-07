# FSDP1 vs FSDP2

Both do the same job with the same collectives. FSDP2 is a rewrite with a simpler way of storing the shards, and it is where new features go.

```python
model = FSDP(model, auto_wrap_policy=ModuleWrapPolicy({Block}))  # FSDP1: a wrapper, one flat parameter per unit

for block in model.blocks:                                       # FSDP2: in place, every parameter a DTensor
    fully_shard(block)
fully_shard(model)
```

Uses the [setup](./02-usage.md#setup-for-these-pages) from the usage page. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## Where FSDP1 stands in torch 2.15

Only what was checked for these notes:

- **It is still there and it works.** Everything on the two previous pages ran on torch 2.15.
- **The docs point away from it.** The [FSDP2 page](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html) says: "If you are currently using FSDP1, consider migrating to FSDP2".
- **Creating an `FSDP(...)` module prints no deprecation warning.** The warnings seen while running these pages were narrower: `NO_SHARD` is deprecated ("please use `DistributedDataParallel` instead"), and so are `state_dict_type()` and the `ShardedTensor` class.
- **Its state-dict switches are deprecated.** `FSDP.state_dict_type()` and `FSDP.set_state_dict_type()` raise a `FutureWarning` that points to `get_state_dict()` / `set_state_dict()`. See [state dicts](./02-usage.md#state-dicts).
- **It does not run without a GPU.** FSDP2 does. See [How It Works](./01-how-it-works.md#it-needs-a-gpu).

---

## What is different

| | FSDP1 | FSDP2 |
|---|---|---|
| API | a wrapper class: `model = FSDP(model, ...)` | a function that changes the module in place: `fully_shard(module)` |
| Module tree | gains wrappers: `model.module.blocks[0].module` | unchanged: `model.blocks[0]` |
| What is sharded | one flat 1D parameter per wrapped unit | every parameter by itself, along dim 0 |
| What a rank holds | an arbitrary slice of the flat parameter | whole rows of each tensor |
| Parameter type | `nn.Parameter` holding a 1D tensor | `DTensor` with `Shard(0)` |
| Choosing the units | `auto_wrap_policy` | you call `fully_shard` on each one |
| Keep weights after forward | `ShardingStrategy.SHARD_GRAD_OP` | `reshard_after_forward=False` |
| Replicate + shard | `ShardingStrategy.HYBRID_SHARD` | a 2D mesh |
| Gradient accumulation without sync | `with model.no_sync():` | `model.set_requires_gradient_sync(False)` |
| Gradient clipping | `model.clip_grad_norm_(...)` | `torch.nn.utils.clip_grad_norm_(model.parameters(), ...)` |
| Full weights for inspection | `with FSDP.summon_full_params(model):` | `module.unshard()`, or `param.full_tensor()` |
| `model.state_dict()` | full tensors by default, gathered on every rank | `DTensor` shards, no communication |
| Runs on CPU | no | yes |

The reasons PyTorch gives for the rewrite (from the [FSDP2 docs](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)):

- **Per-parameter sharding is easier to reason about.** With a flat parameter, "what data is present on each worker" is hard to say, and so is changing the sharding. With dim-0 sharding a rank holds rows.
- **Sharded state dicts need no communication.** FSDP1 has to gather to produce a state dict in the usual format.
- **Memory use is predictable.** FSDP2 manages the gathered buffers without the mechanism that made FSDP1 need `limit_all_gathers`.
- **More manual control**, such as [prefetching](../05-fsdp2/04-tuning-and-gotchas.md#prefetching).

---

## Argument by argument

From the [migration guide](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html#fsdp1-to-fsdp2-migration-guide) in the PyTorch tutorials. Not every row was run for these notes.

| FSDP1 | FSDP2 |
|---|---|
| `auto_wrap_policy=ModuleWrapPolicy({Block})` | call `fully_shard(module)` on each `Block` yourself, then on the root |
| `sharding_strategy=FULL_SHARD` | `reshard_after_forward=True` (the default) |
| `sharding_strategy=SHARD_GRAD_OP` | `reshard_after_forward=False` |
| `sharding_strategy=HYBRID_SHARD` | `reshard_after_forward=True` with a 2D mesh |
| `sharding_strategy=_HYBRID_SHARD_ZERO2` | `reshard_after_forward=False` with a 2D mesh |
| `cpu_offload=CPUOffload(offload_params=True)` | `offload_policy=CPUOffloadPolicy()` |
| `backward_prefetch=BACKWARD_PRE` | always on. `BACKWARD_POST` has no equivalent |
| `mixed_precision=MixedPrecision(...)` | `mp_policy=MixedPrecisionPolicy(...)`. No `buffer_dtype`: FSDP2 does not manage buffers. `output_dtype` is new |
| `device_id` | taken from the mesh |
| `sync_module_states=True` | gone. Broadcast a state dict from rank 0 with the checkpoint API if you need it |
| `forward_prefetch=True` | `set_modules_to_forward_prefetch(...)` |
| `limit_all_gathers` | not needed |
| `use_orig_params` | always the original parameters. There is no flat parameter |
| `ignored_modules`, `ignored_states` | `ignored_params` |
| `param_init_fn` | gone. Initialize the model yourself after `fully_shard` |
| `with model.no_sync():` | `model.set_requires_gradient_sync(False)` |

---

## Moving a model over

The steps:

1. Change the import to `from torch.distributed.fsdp import fully_shard`.
2. Replace the wrapping policy with a loop that calls `fully_shard` on the same modules, then call it on the root.
3. Remove every `.module` from paths into the model.
4. Create the optimizer after `fully_shard`, as before.
5. Replace the keyword arguments using the table above.
6. Replace `model.clip_grad_norm_`, `no_sync` and `summon_full_params`.

**Checkpoints carry over**, if they were saved with `get_state_dict` and DCP as on the [usage page](./02-usage.md#checkpoints). Here the checkpoint written there by the FSDP1 model is loaded into the same network under FSDP2:

```python
from torch.distributed.fsdp import fully_shard

torch.manual_seed(123)
model = Net().to(device)  # the same model class, now with FSDP2
for block in model.blocks:
    fully_shard(block)
fully_shard(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

dcp.load({"app": AppState(model, optimizer)}, checkpoint_id="checkpoint_fsdp1/step_5")  # written by FSDP1

a = fingerprint(model)
loss = train(model, optimizer, [5])
if rank == 0:
    show("FSDP2 model from the FSDP1 checkpoint | fingerprint:", a, "| loss of the next step:", round(loss, 6))
# [rank 0] FSDP2 model from the FSDP1 checkpoint | fingerprint: -0.5991 | loss of the next step: 0.902325
```

Compare with the numbers printed when it was [saved](./02-usage.md#checkpoints): the same fingerprint, and the same loss for the next step. So the weights and the optimizer state both arrived, although one side stores flat slices and the other stores rows.

---

## Measured side by side

The 403M-parameter model and the script from the [FSDP2 measurements](../05-fsdp2/01-how-it-works.md#measured-memory-against-ddp). Every row is its own run in fresh processes:

```text
[rank 0] model: 403M parameters = 1.50 GiB in float32, AdamW, 4x Tesla T4
[rank 0] mode                                    peak memory  time per step
[rank 0] FSDP1, FULL_SHARD                          1.94 GiB         900 ms
[rank 0] FSDP2                                      1.96 GiB         954 ms
[rank 0] FSDP1, SHARD_GRAD_OP                       2.93 GiB         624 ms
[rank 0] FSDP2, reshard_after_forward=False         2.84 GiB         661 ms
```

- **The same memory.** 1.94 against 1.96 GiB with the weights freed after forward, and 2.93 against 2.84 GiB with the weights kept.
- **About the same speed.** The differences are inside the noise of this machine: FSDP2's default alone measured between 910 and 975 ms over five runs.
- This fits what the PyTorch docs say about the rewrite: a simpler representation "while preserving similar throughput performance".

So the reason to move to FSDP2 is not speed or memory. It is the simpler model of what each rank holds, the state dicts without communication, and that new features are added there.

<details>
<summary>The script that produced these numbers (run once per mode)</summary>

```python
"""Peak GPU memory per rank and time per step, for one way of training.   torchrun --nproc-per-node=4 memory.py

Run it once per MODE. Each run starts in fresh processes, so nothing is left over from another mode."""
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy, fully_shard
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel

MODE = "FSDP1, FULL_SHARD"
# "DDP" | "DDP, gradient_as_bucket_view=True"
# "FSDP2" | "FSDP2, reshard_after_forward=False" | "FSDP2, root only (one group)"
# "FSDP1, FULL_SHARD" | "FSDP1, SHARD_GRAD_OP"
PRINT_HEADER = True

dist.init_process_group("nccl")
rank, world_size = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
device = "cuda"
mesh = init_device_mesh(device, (world_size,))

DIM, DEPTH, BATCH, STEPS, WARMUP = 2048, 12, 64, 8, 3
GIB = 2**30


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(20, DIM)
        self.blocks = nn.ModuleList(Block(DIM) for _ in range(DEPTH))
        self.head = nn.Linear(DIM, 4)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def build(mode):
    torch.manual_seed(0)
    model = Net().to(device)
    if mode.startswith("DDP"):
        return DistributedDataParallel(model, gradient_as_bucket_view="bucket_view" in mode)
    if mode.startswith("FSDP1"):
        strategy = ShardingStrategy.SHARD_GRAD_OP if "SHARD_GRAD_OP" in mode else ShardingStrategy.FULL_SHARD
        return FullyShardedDataParallel(model, auto_wrap_policy=ModuleWrapPolicy({Block}), sharding_strategy=strategy)
    if "root only" in mode:
        return fully_shard(model, mesh=mesh)
    kwargs = {"reshard_after_forward": False} if "reshard_after_forward=False" in mode else {}
    for block in model.blocks:
        fully_shard(block, mesh=mesh, **kwargs)
    return fully_shard(model, mesh=mesh, **kwargs)


model = build(MODE)
n_params = sum(p.numel() for p in Net().parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
g = torch.Generator().manual_seed(rank)
x = torch.randn(BATCH, 20, generator=g).to(device)
y = torch.randint(0, 4, (BATCH,), generator=g).to(device)

for step in range(STEPS):
    if step == WARMUP:  # time only the later steps
        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
    optimizer.zero_grad()
    F.cross_entropy(model(x), y).backward()
    optimizer.step()
torch.cuda.synchronize()
dist.barrier()
ms_per_step = (time.perf_counter() - start) / (STEPS - WARMUP) * 1000

peak = torch.tensor([torch.cuda.max_memory_allocated() / GIB], device=device)
dist.all_reduce(peak, op=dist.ReduceOp.MAX)  # the largest value over the 4 ranks

if rank == 0:
    if PRINT_HEADER:
        print(f"[rank 0] model: {n_params / 1e6:.0f}M parameters = {n_params * 4 / GIB:.2f} GiB in float32, AdamW, {world_size}x {torch.cuda.get_device_name(0)}")
        print(f"[rank 0] {'mode':38s} {'peak memory':>12s} {'time per step':>14s}")
    print(f"[rank 0] {MODE:38s} {peak.item():8.2f} GiB {ms_per_step:11.0f} ms")

dist.destroy_process_group()
```

</details>

---

## References

- [FSDP2 documentation (2.15)](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html), with the comparison to FSDP1
- [FSDP1 documentation (2.15)](https://docs.pytorch.org/docs/2.15/fsdp.html)
- [Getting Started with FSDP2, and the migration guide](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [The FSDP2 design RFC](https://github.com/pytorch/pytorch/issues/114299)
