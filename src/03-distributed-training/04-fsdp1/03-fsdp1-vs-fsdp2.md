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

The short version, then each row in detail:

| | FSDP1 | FSDP2 |
|---|---|---|
| [How the weights are cut](#flat-parameter-against-per-parameter-sharding) | all tensors of a unit joined into one flat 1D parameter, cut into equal pieces | every parameter by itself, along dim 0 |
| What a rank holds | an arbitrary slice of the flat vector | whole rows of each tensor |
| Parameter type | `nn.Parameter` holding a 1D tensor | `DTensor` with `Shard(0)` |
| [`model.state_dict()`](#state-dicts-why-fsdp2-needs-no-communication) | gathers (`all_gather`) to rebuild the tensors | returns the shards as they are: no communication |
| [GPU memory](#gpu-memory-record_stream-and-the-rate-limiter) | `record_stream`, bounded by a rate limiter that blocks the CPU | explicit waits between streams: the same memory every step |
| [API](#the-api-a-wrapper-against-in-place) | a wrapper class: `model = FSDP(model, ...)` | a function that changes the module in place: `fully_shard(module)` |
| Module tree and names | gains wrappers: `model.module.blocks[0].module` | unchanged: `model.blocks[0]` |
| Choosing the units | `auto_wrap_policy` | you call `fully_shard` on each one |
| [Control over communication](#control-over-communication) | flags in the constructor | methods on the module, changeable at runtime |
| Keep weights after forward | `ShardingStrategy.SHARD_GRAD_OP` | `reshard_after_forward=False` |
| Replicate + shard | `ShardingStrategy.HYBRID_SHARD` | a 2D mesh |
| Gradient accumulation without sync | `with model.no_sync():` | `model.set_requires_gradient_sync(False)` |
| Gradient clipping | `model.clip_grad_norm_(...)` | `torch.nn.utils.clip_grad_norm_(model.parameters(), ...)` |
| Full weights for inspection | `with FSDP.summon_full_params(model):` | `module.unshard()`, or `param.full_tensor()` |
| Runs on CPU | no | yes |
| Speed and memory | [the same](#measured-side-by-side) | [the same](#measured-side-by-side) |

The collectives are the same in both: an `all_gather` of the weights before a unit runs, a `reduce_scatter` of its gradients after. What changed is **how the shards are stored**, and almost every other difference follows from that.

### Flat parameter against per-parameter sharding

<img src="images/fsdp1_flat_parameter_vs_fsdp2_per_parameter.svg" alt="Top, FSDP1: four tensors of 12, 4, 8 and 2 numbers are joined into one strip of 26 numbers plus 2 of padding, and cut into four pieces of 7. Rank 1's piece holds the last numbers of the first tensor and the first numbers of the second. Bottom, FSDP2: each tensor is cut by itself along its first dimension, so a rank holds whole rows, and a tensor with only two rows gives ranks 2 and 3 nothing." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

**FSDP1: flat-parameter sharding.** One FSDP unit (a wrapped module) does three things to its tensors, in the words of the docs: it "flattens, concatenates, and chunks" them.

```text
0.weight (4, 3)   0.bias (4,)   1.weight (2, 4)   1.bias (2,)        the unit's tensors
     12 numbers     4 numbers       8 numbers      2 numbers

flatten each, join them end to end, pad to a multiple of 4:
[ 0 1 2 3 4 5 6 | 7 8 9 10 11 12 13 | 14 15 16 17 18 19 20 | 21 22 23 24 25 pad pad ]
      rank 0             rank 1                rank 2                  rank 3
```

That one long vector is the **flat parameter**. The module's real parameter is a 1D `nn.Parameter` holding this rank's chunk of it. The original tensors (`0.weight`, ...) no longer exist as parameters. They are rebuilt as **views into the gathered flat parameter** while the unit runs. ([Run on real ranks](./01-how-it-works.md#the-flat-parameter).)

**FSDP2: per-parameter sharding.** No joining. Every parameter stays its own tensor and is cut along its first dim. The same four tensors:

```python
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

mesh = init_device_mesh(device, (world_size,))
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2)).to(device)  # the same 26 numbers as in the flat-parameter example
fully_shard(model, mesh=mesh)

mine = {name: tuple(p.to_local().shape) for name, p in model.named_parameters()}
show("my piece of each tensor:", mine, "| numbers:", sum(p.to_local().numel() for p in model.parameters()))
# [rank 0] my piece of each tensor: {'0.weight': (1, 3), '0.bias': (1,), '1.weight': (1, 4), '1.bias': (1,)} | numbers: 9
# [rank 1] my piece of each tensor: {'0.weight': (1, 3), '0.bias': (1,), '1.weight': (1, 4), '1.bias': (1,)} | numbers: 9
# [rank 2] my piece of each tensor: {'0.weight': (1, 3), '0.bias': (1,), '1.weight': (0, 4), '1.bias': (0,)} | numbers: 4
# [rank 3] my piece of each tensor: {'0.weight': (1, 3), '0.bias': (1,), '1.weight': (0, 4), '1.bias': (0,)} | numbers: 4
```

Every rank holds **rows**: one row of `0.weight`, one entry of `0.bias`. `1.weight` has only 2 rows for 4 ranks, so ranks 2 and 3 get none of it.

What follows from the choice:

| | Flat parameter (FSDP1) | Per parameter, dim 0 (FSDP2) |
|---|---|---|
| A rank's piece | 7 numbers that cross the borders of tensors: rank 1 has the end of `0.weight` and the start of `0.bias` | whole rows of each tensor |
| Is the piece meaningful by itself | no: a slice of a vector | yes: rows of a named weight, as a `DTensor` |
| "What does rank 2 hold of `fc1.weight`?" | needs the offsets of every tensor inside the flat vector | rows `2/N` to `3/N` |
| Split between ranks | exactly even: 7, 7, 7, 7 (with padding) | follows the row counts: 9, 9, 4, 4 here. A tensor with fewer rows than ranks leaves ranks empty |
| Parameter names | `_flat_param` (the originals only with `use_orig_params=True`, as views) | the original names, unchanged |
| The optimizer steps on | the flat 1D chunk (the same hyperparameters for everything in the unit, unless `use_orig_params=True`) | each parameter's shard: per-parameter weight decay and learning rates work as usual |
| Changing how one tensor is sharded | not possible: it is welded into the vector | per parameter: `shard_placement_fn` picks another dim |
| Fits other parallelism | no | yes: a `DTensor` can carry more placements, so FSDP composes with tensor parallelism on a larger mesh |

- **The even split is the one thing the flat parameter does better.** On a real model the difference is tiny: big weights have far more rows than there are ranks.
- **Everything else favours per-parameter sharding**, and all of it comes from the same fact: a rank's piece is a real, named piece of a tensor.

### State dicts: why FSDP2 needs no communication

`model.state_dict()` has to return **named tensors**: `blocks.0.fc1.weight -> tensor`.

**FSDP1 cannot do that from what it stores.** A rank stores a chunk of the flat parameter. A chunk of the flat vector is not a piece of `blocks.0.fc1.weight` with a shape: it may hold the tail of one tensor and the head of the next. To hand out named tensors, FSDP1 first has to rebuild them, and that takes an `all_gather` of every unit:

| FSDP1 state dict type | What `state_dict()` does (from `_state_dict_utils.py`) | Communication |
|---|---|---|
| `FULL_STATE_DICT` (the default) | gathers every flat parameter, returns the full tensors | `all_gather`, and the full model on every rank |
| `SHARDED_STATE_DICT` | gathers every flat parameter, **then cuts each tensor again**, this time per tensor, into a `ShardedTensor` | `all_gather` too: the gather is needed just to re-chunk |
| `LOCAL_STATE_DICT` | returns the flat chunks as they are | none, but the keys are `_flat_param`: the chunks only make sense for this wrapping and this number of ranks |

So even FSDP1's *sharded* state dict is not free: to produce per-tensor shards out of a flat chunk, it gathers the whole unit and chunks it again. (Seen on real ranks in [state dicts](./02-usage.md#state-dicts).)

**FSDP2 already stores exactly what a sharded state dict is.** Its parameters are `DTensor`s under their original names, each holding this rank's rows. `state_dict()` is the ordinary `nn.Module.state_dict()`: it returns the registered parameters. Nothing is rebuilt, so nothing is sent:

```python
from torch.distributed.tensor.debug import CommDebugMode

model = sharded_net()
with CommDebugMode() as comm:
    sd = model.state_dict()
name, value = next(iter(sd.items()))
keys = list(sd)[:3]
if rank == 0:
    show("collectives during model.state_dict():", comm.get_total_counts(), "| keys:", keys)
show(f"{name}: {type(value).__name__} {value.placements} global {tuple(value.shape)} local {tuple(value.to_local().shape)}")
# [rank 0] collectives during model.state_dict(): 0 | keys: ['embed.weight', 'embed.bias', 'blocks.0.norm.weight']
# [rank 0] embed.weight: DTensor (Shard(dim=0),) global (64, 20) local (16, 20)
# [rank 1] embed.weight: DTensor (Shard(dim=0),) global (64, 20) local (16, 20)
# [rank 2] embed.weight: DTensor (Shard(dim=0),) global (64, 20) local (16, 20)
# [rank 3] embed.weight: DTensor (Shard(dim=0),) global (64, 20) local (16, 20)
```

(`sharded_net` is the FSDP2 helper from [its usage page](../05-fsdp2/02-usage.md#setup-for-these-pages).)

- **0 collectives.** The keys are the model's own names, and each value says what it is: a `(64, 20)` tensor of which this rank has `(16, 20)`.
- **This is what makes checkpointing cheap.** [DCP](../05-fsdp2/03-checkpointing.md#save-and-load-with-dcp) takes these shards and writes one file per rank, with no gather and never a full tensor in memory. Loading on a different number of ranks works because every shard carries its global shape and offset.
- **The price: FSDP2 has no built-in full state dict.** In FSDP1 the default `state_dict()` is the full one. In FSDP2 you ask for it: `param.full_tensor()` per tensor, or [the DCP converter](../05-fsdp2/03-checkpointing.md#one-normal-file).

The docs call these "communication-free (sharded) state dicts". "Sharded" is the word: each rank's dict holds its own shards of every tensor.

### GPU memory: `record_stream` and the rate limiter

Both versions run their collectives on **separate CUDA streams**, so that the `all_gather` of the next unit overlaps with the compute of the current one. A tensor is then produced on one stream and used on another, and the allocator must not reuse its memory while the other stream still needs it. The two versions solve this differently.

**FSDP1 uses `Tensor.record_stream`.** That call tells PyTorch's caching allocator: "this memory is also in use on that stream". When the tensor is freed, the allocator does not hand the block back at once. It waits until the work queued on that stream is done, and it only finds that out later, when it checks.

- **Frees are delayed, and by an amount that varies.** Memory that the program has already let go of stays occupied for a while. The peak is higher than the bookkeeping says, and it changes from run to run.
- **The fix in FSDP1 is the rate limiter, `limit_all_gathers=True`** (the default). It makes the CPU thread **wait** so that at most two units are gathered at a time: the one computing and the one prefetched. From the docstring: it "explicitly synchronizes the CPU thread". That bounds the memory, by pausing the thread that issues the work.

**FSDP2 does not use `record_stream`.** It keeps its own reference to each gathered buffer and makes the streams wait on each other with explicit CUDA events (`wait_event`) before a buffer is released or reused. The allocator never has to guess.

- **Memory is deterministic**: the same peak every step and every run, and the peak is what the design says (the shards plus the groups currently gathered). The docs: it "ensures deterministic and expected memory usage".
- **No CPU blocking and no flag.** `limit_all_gathers` has no FSDP2 equivalent because the problem it bounds is gone.

In numbers the two come out [the same](#measured-side-by-side) on this benchmark. The gain is predictability near the memory limit, where an unexpected extra block is an out-of-memory error.

(The mechanism is from the FSDP2 docs and the source: `record_stream` appears throughout FSDP1's `_runtime_utils.py` and `_flat_param.py`, and FSDP2's `_fsdp_param_group.py` uses events and `wait_event` instead. It was not measured separately here.)

### The API: a wrapper against in place

<img src="images/fsdp1_wrapper_vs_fsdp2_in_place.svg" alt="Left, FSDP1: an FSDP wrapper contains the Net, and inside the Net every Block is again inside its own FSDP wrapper. Each wrapper owns one flat parameter. Right, FSDP2: the Net and its Blocks stay where they are, their classes become FSDPNet and FSDPBlock, and each is one group." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

| | FSDP1 | FSDP2 |
|---|---|---|
| Applying it | `model = FSDP(model, ...)` returns a **new wrapper module** | `fully_shard(model)` changes the module **in place** |
| The module tree | every unit is wrapped: `model.module.blocks[0].module.fc1` | the same as before: `model.blocks[0].fc1` |
| Parameter names | get `_fsdp_wrapped_module.` in them | unchanged |
| The class | `FullyShardedDataParallel` | your class, plus `FSDPModule`: `isinstance(model, Net)` still holds |
| Your own methods and attributes | behind `.module` | still on the model |
| Which modules become units | `auto_wrap_policy` decides, at construction | you call `fully_shard` on each, bottom-up |
| Initialisation | `param_init_fn`, `sync_module_states` | not FSDP's business: build the model [on `meta`](../05-fsdp2/02-usage.md#a-model-that-does-not-fit-on-one-gpu) and fill it yourself |

- **Unchanged names are the practical win.** Checkpoint keys, weight-decay filters by name, hooks and LoRA-style code that walks the module tree keep working.
- **Explicit calls replace the policy.** More typing, and nothing hidden: a group is exactly one `fully_shard` call.

### Control over communication

FSDP1 fixes its behaviour in the constructor. FSDP2 exposes it as methods on the module, which can be called between steps:

| What | FSDP1 | FSDP2 |
|---|---|---|
| Free weights after forward | `sharding_strategy`, fixed | `reshard_after_forward`, and `set_reshard_after_forward()` at any time |
| Prefetch in forward | `forward_prefetch=True`: the next unit | `set_modules_to_forward_prefetch([...])`: any modules you name |
| Prefetch in backward | `backward_prefetch=BACKWARD_PRE` or `BACKWARD_POST` | `set_modules_to_backward_prefetch([...])` |
| Skip the gradient sync | `with model.no_sync():` | `set_requires_gradient_sync(False)` |
| Gather or free by hand | `summon_full_params` (a context manager) | `unshard()`, `reshard()` |

All of them are in the [FSDP2 method table](../05-fsdp2/02-usage.md#fsdpmodule-methods).

### What FSDP2 gives up

- **No built-in full state dict** (see above).
- **No automatic wrapping.** No `auto_wrap_policy`.
- **No buffer handling.** FSDP1 can cast and sync buffers (`buffer_dtype`, `sync_module_states`). FSDP2 leaves buffers alone.
- **An uneven split** when tensors have few rows.
- The removed arguments are in the [table below](#argument-by-argument).

### In a few sentences

For when someone asks "how is FSDP2 different from FSDP1":

1. **Same algorithm, different storage.** Both shard weights, gradients and optimizer state and use `all_gather` and `reduce_scatter`. FSDP1 flattens and concatenates all tensors of a unit into one 1D flat parameter and chunks that. FSDP2 shards every parameter by itself along dim 0 and represents it as a `DTensor`.
2. **So in FSDP2 a rank's piece means something**: rows of a named weight. In FSDP1 it is a slice of a vector that crosses tensor borders.
3. **So FSDP2's sharded state dict is free.** `state_dict()` just returns the `DTensor` shards. FSDP1 has to `all_gather` to rebuild the named tensors, even for its sharded format.
4. **Memory is deterministic.** FSDP2 avoids `record_stream` and synchronises its streams explicitly, so it needs no `limit_all_gathers` rate limiter that blocks the CPU.
5. **The API is in place.** `fully_shard(module)` instead of a wrapper: the module tree and the parameter names do not change, and prefetching and resharding are controlled by methods.
6. **Not faster.** Throughput and peak memory are about the same. The reasons to move are usability, cheap checkpoints, predictable memory and composing with other parallelism.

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
