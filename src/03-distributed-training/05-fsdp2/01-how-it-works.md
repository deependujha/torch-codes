# How It Works

FSDP cuts every weight into one piece per GPU, and each GPU stores only its piece. To run a layer, the pieces are gathered into the full weight for a moment and then dropped again.

```python
fully_shard(model)  # every parameter becomes a DTensor with Shard(0)
```

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## The problem: every GPU holds everything

With [DDP](../03-ddp/intro.md) every GPU has its own full copy of the model. Training needs more than the weights:

| Per GPU | Size |
|---|---|
| weights | 1x |
| gradients | 1x |
| optimizer state (AdamW keeps two tensors per weight) | 2x |
| **total** | **4x the model** |

Every GPU pays this in full. Going from 1 GPU to 8 gives 8 times the compute, but the largest model you can train stays the same.

<img src="images/fsdp_vs_ddp_what_each_gpu_holds.svg" alt="Left, DDP: each of the 4 ranks holds the complete weights, gradients and optimizer state. Right, FSDP: each rank holds only one quarter of each, a different quarter per rank." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

---

## The idea

The copies are all identical. So there is no need to store them N times:

1. **Shard.** Cut every weight into N pieces along its first dim. Rank `i` keeps piece `i`. The gradients and the optimizer state are cut the same way.
2. **Gather just in time.** A layer cannot compute with a piece of its weight. Right before a block runs, every rank collects the other ranks' pieces: an [`all_gather`](../01-communication-primitives.md#all_gather). Now it has the full weights of that one block.
3. **Free right after.** Once the block is done, the full weights are dropped. Only the rank's own piece stays.
4. **Shard the gradient.** After the block's backward every rank has a full-size gradient, computed on its own batch. A [`reduce_scatter`](../01-communication-primitives.md#reduce_scatter) averages them over the ranks and gives each rank only the rows that belong to its piece.
5. **Step locally.** Every rank updates its own piece with its own piece of the gradient. No communication.

The stored memory goes from `4x` the model to `4x / N`, plus the full weights of the one block that is running.

The name, read backwards:

- **data parallel**: as in DDP, every rank runs the whole model on its own batch. The model is not split into parts that different GPUs compute. Only its *storage* is split.
- **fully sharded**: weights, gradients and optimizer state are all sharded.

> [!NOTE]
> In terms of the [DTensor page](../02-device-mesh-and-dtensor.md#redistribute): the weights live as `Shard(0)`. Step 2 is `Shard -> Replicate`. Step 4 is `Partial -> Shard`. DDP keeps the weights as `Replicate` and does `Partial -> Replicate` (an `all_reduce`) on the gradients.

---

## One weight, by hand

The whole mechanism for a single `(8, 4)` weight on 4 ranks, written with the tools from the previous two pages, and then checked against `fully_shard`.

<img src="images/fsdp_one_weight_shard_gather_reduce.svg" alt="Three stages for an 8 by 4 weight on 4 ranks. Stored: each rank holds 2 of the 8 rows. While its layer runs: every rank holds all 8 rows. Its gradient afterwards: each rank again holds 2 rows." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

mesh = init_device_mesh(device, (world_size,))
torch.manual_seed(0)
layer = nn.Linear(4, 8, bias=False).to(device)  # the same (8, 4) weight on every rank
g = torch.Generator().manual_seed(100 + rank)
x = torch.randn(16, 4, generator=g).to(device)  # a different batch on every rank

# 1. shard: every rank keeps 2 of the 8 rows
w_shard = distribute_tensor(layer.weight.detach(), mesh, [Shard(0)])

# 2. before forward: all_gather. Shard -> Replicate gives the full weight back, as a normal tensor
w_full = w_shard.redistribute(placements=[Replicate()]).to_local().requires_grad_()

# 3. forward and backward on this rank's own batch: a full-size gradient, different on every rank
loss = (x @ w_full.T).pow(2).mean()
loss.backward()

# 4. after backward: reduce_scatter. Average the 4 gradients, each rank keeps the rows of its own shard
g_shard = torch.empty_like(w_shard.to_local())
dist.reduce_scatter_tensor(g_shard, w_full.grad, op=dist.ReduceOp.AVG)

# the same step done by FSDP
fully_shard(layer, mesh=mesh)
layer(x).pow(2).mean().backward()
same = torch.allclose(g_shard, layer.weight.grad.to_local(), atol=1e-6)

show("my shard", tuple(w_shard.to_local().shape), "| gathered weight", tuple(w_full.shape),
     "| my gradient shard", tuple(g_shard.shape), "| same as fully_shard:", same)
# [rank 0] my shard (2, 4) | gathered weight (8, 4) | my gradient shard (2, 4) | same as fully_shard: True
# [rank 1] my shard (2, 4) | gathered weight (8, 4) | my gradient shard (2, 4) | same as fully_shard: True
# [rank 2] my shard (2, 4) | gathered weight (8, 4) | my gradient shard (2, 4) | same as fully_shard: True
# [rank 3] my shard (2, 4) | gathered weight (8, 4) | my gradient shard (2, 4) | same as fully_shard: True
```

- Every rank stores `(2, 4)`, computes with `(8, 4)`, and ends with a `(2, 4)` gradient.
- **`op=AVG`**: the four gradients come from four different batches. Their average is the gradient of the mean loss over all four batches together, the same thing DDP computes.
- The last column is the point: four lines of collectives reproduce what `fully_shard` does.

---

## A whole step

A model has many layers, and FSDP handles them one **group** at a time. One call to `fully_shard` makes one group: its parameters are gathered together, in one collective.

<img src="images/fsdp_step_timeline.svg" alt="A timeline of one training step for a model with three blocks. In the forward half, block 0, block 1 and block 2 each have their full weights in memory only while they run. In the backward half the order is block 2, block 1, block 0, each holding full weights and gradients until a reduce_scatter. A bar along the bottom shows that the rank's own shards are always in memory." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

To see the real thing, wrap the two collectives FSDP calls and log them next to the forward and backward of each layer. Three layers of 64 numbers each (16 per rank) and a head of 32 numbers (8 per rank):

```python
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

log = []


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(8, 8, bias=False) for _ in range(3))  # 64 numbers each
        self.head = nn.Linear(8, 4, bias=False)                                     # 32 numbers

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = torch.relu(layer(x))
            log.append(f"    forward of layers.{i}")
            x.register_hook(lambda grad, i=i: log.append(f"    backward of layers.{i}"))
        return self.head(x)


mesh = init_device_mesh(device, (world_size,))
torch.manual_seed(0)
model = Tiny().to(device)
for layer in model.layers:
    fully_shard(layer, mesh=mesh)  # one group per layer
fully_shard(model, mesh=mesh)      # the root group: what is left, here the head

# wrap the two collectives FSDP uses, to see when they run
real_all_gather, real_reduce_scatter = dist.all_gather_single, dist.reduce_scatter_single


def all_gather_single(output_tensor, input_tensor, **kwargs):
    log.append(f"all_gather      {input_tensor.numel():2d} from each rank -> {output_tensor.numel()}")
    return real_all_gather(output_tensor, input_tensor, **kwargs)


def reduce_scatter_single(output, input, **kwargs):
    log.append(f"reduce_scatter  {input.numel():2d} on each rank -> {output.numel()} kept")
    return real_reduce_scatter(output=output, input=input, **kwargs)


dist.all_gather_single, dist.reduce_scatter_single = all_gather_single, reduce_scatter_single

loss = model(torch.randn(4, 8, device=device)).sum()
log.append("loss.backward()")
loss.backward()

if rank == 0:
    for line in log:
        show(line)
# [rank 0] all_gather       8 from each rank -> 32
# [rank 0] all_gather      16 from each rank -> 64
# [rank 0]     forward of layers.0
# [rank 0] all_gather      16 from each rank -> 64
# [rank 0]     forward of layers.1
# [rank 0] all_gather      16 from each rank -> 64
# [rank 0]     forward of layers.2
# [rank 0] loss.backward()
# [rank 0] all_gather      16 from each rank -> 64
# [rank 0]     backward of layers.2
# [rank 0] all_gather      16 from each rank -> 64
# [rank 0] reduce_scatter  64 on each rank -> 16 kept
# [rank 0]     backward of layers.1
# [rank 0] all_gather      16 from each rank -> 64
# [rank 0] reduce_scatter  64 on each rank -> 16 kept
# [rank 0]     backward of layers.0
# [rank 0] reduce_scatter  32 on each rank -> 8 kept
# [rank 0] reduce_scatter  64 on each rank -> 16 kept
```

Reading it from the top:

| Lines | What happened |
|---|---|
| `all_gather 8 -> 32` | The **root group** (the head) is gathered first, when `model(...)` is entered. |
| `all_gather 16 -> 64`, `forward of layers.0` | Layer 0 is gathered, runs, and is freed. The same for layers 1 and 2. |
| `loss.backward()` | |
| `all_gather`, `backward of layers.2` | Backward goes in reverse. Layer 2 was freed after its forward, so it is gathered **again**. |
| `all_gather`, `reduce_scatter 64 -> 16 kept` | Layer 2's gradient is reduced: 64 numbers on each rank become 16. The `all_gather` just before it is already layer 1's: FSDP starts the next gather early so that it overlaps with computation (prefetching). |
| last two `reduce_scatter`s | The gradients of the root group and of layer 0, flushed when backward ends. |

Two things to notice:

- **The root group behaves differently.** It is gathered once at the start and is not gathered again in backward: it stays in memory for the whole step. That is the default for the root ([`reshard_after_forward=False`](./04-tuning-and-gotchas.md#reshard_after_forward)), because backward begins with it anyway.
- **Every other group is gathered twice per step**, once for forward and once for backward. This is the price of freeing it in between.

---

## Measured: memory against DDP

The same model and optimizer, trained with DDP and with FSDP2 on 4 GPUs. Every row is its own run in fresh processes. The numbers are the largest value over the 4 ranks.

```text
[rank 0] model: 403M parameters = 1.50 GiB in float32, AdamW, 4x Tesla T4
[rank 0] mode                                    peak memory  time per step
[rank 0] DDP                                        9.00 GiB         693 ms
[rank 0] DDP, gradient_as_bucket_view=True          7.50 GiB         679 ms
[rank 0] FSDP2                                      1.96 GiB         910 ms
[rank 0] FSDP2, reshard_after_forward=False         2.84 GiB         681 ms
[rank 0] FSDP2, root only (one group)               4.19 GiB         796 ms
```

<img src="images/fsdp2_measured_memory.svg" alt="Horizontal bars of peak GPU memory per rank for a 403M-parameter model whose weights take 1.50 GiB. DDP: 9.00 GiB and 693 ms per step. DDP with gradient_as_bucket_view=True: 7.50 GiB and 679 ms. FSDP2: 1.96 GiB and 910 ms. FSDP2 with reshard_after_forward=False: 2.84 GiB and 681 ms. FSDP2 with only the root sharded: 4.19 GiB and 796 ms." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own chart of the numbers above.*

Peak memory is `torch.cuda.max_memory_allocated()`: the most that was ever in use on a GPU.

- **DDP needs 9.00 GiB**, six times the model. The 4x from the table at the top is the floor: 6.0 GiB. The rest is DDP's communication buffers. By default it keeps the gradients a second time in its buckets, which `gradient_as_bucket_view=True` avoids: 7.50 GiB. What that argument does, with its pros and cons, is in the [DDP notes](../03-ddp/04-gotchas-and-tuning.md#gradient_as_bucket_view).
- **FSDP2 needs 1.96 GiB**, 4.6 times less. The stored pieces are a quarter of 6.0 GiB, so 1.50 GiB. The other 0.46 GiB is what is gathered at the peak: the full weights and gradients of the block in backward (0.125 GiB each), and the buffers of the collectives in flight.
- **It is slower here: 910 ms per step against 693 ms.** Every block is gathered twice per step.
- **`reshard_after_forward=False`: 2.84 GiB and 681 ms.** The full weights stay in memory from forward until backward is done with them. One gather per block is saved, and the step is as fast as DDP's at a third of DDP's memory. Everything about this knob (what it does to memory during a step, why it is not DDP, how it relates to ZeRO stage 2, when to use it) is on the [tuning page](./04-tuning-and-gotchas.md#reshard_after_forward).
- **Root only: 4.19 GiB.** The whole model is one group, so all weights and all gradients are full at the same time. Most of the saving is gone. See [Groups](#groups).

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

MODE = "FSDP2"
# "DDP" | "DDP, gradient_as_bucket_view=True"
# "FSDP2" | "FSDP2, reshard_after_forward=False" | "FSDP2, root only (one group)"
# "FSDP1, FULL_SHARD" | "FSDP1, SHARD_GRAD_OP"
PRINT_HEADER = False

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

## What it costs

FSDP trades memory for communication. Per group, per step:

| | DDP | FSDP2 | FSDP2, weights kept after forward |
|---|---|---|---|
| before forward | | `all_gather` of the weights | `all_gather` of the weights |
| before backward | | `all_gather` again | |
| after backward | `all_reduce` of the gradients | `reduce_scatter` of the gradients | `reduce_scatter` of the gradients |

In the usual ring implementation an `all_reduce` is a `reduce_scatter` followed by an `all_gather`, so it moves about as much data as the two together. Counted that way, DDP moves 2 units per step, FSDP2 moves 3, and FSDP2 with the weights kept moves 2.

What decides the real cost is how well the communication **overlaps** with computation. FSDP issues its collectives asynchronously and starts the next group's gather while the current group is computing. The "time per step" column above is the result on one machine with four T4s. On other hardware, measure.

---

## Groups

One call to `fully_shard(module)` makes **one group** out of the parameters of `module` that are not in a group yet. A group is the unit of everything: gathered in one `all_gather`, freed together, reduced in one `reduce_scatter`.

That is why the calls go **bottom-up**: first each block, then the root.

```text
fully_shard(block) for every block      -> one group per block
fully_shard(model)                      -> one more group: whatever is left (embedding, head, ...)
```

- **Small groups keep the peak low.** The peak is the shards plus the largest group that is gathered. With one group per block that is one block.
- **Calling `fully_shard` only on the root makes the whole model one group.** Everything is gathered at once, and the peak is the full model again. That is the last row of the table above.
- **Many tensors in one collective is efficient.** A group gathers all its weights and biases with a single `all_gather`, not one per tensor.

How to choose the groups is on the [tuning page](./04-tuning-and-gotchas.md#choosing-the-groups).

---

## Where it comes from

FSDP is PyTorch's version of an idea known as **ZeRO stage 3**, from the DeepSpeed paper [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). The stages name what is sharded: optimizer state only (1), plus gradients (2), plus the weights themselves (3). FSDP's default is stage 3. With `reshard_after_forward=False` it behaves like stage 2 while a step computes: see [the comparison](./04-tuning-and-gotchas.md#is-false-the-same-as-ddp).

Next: [Usage](./02-usage.md).
