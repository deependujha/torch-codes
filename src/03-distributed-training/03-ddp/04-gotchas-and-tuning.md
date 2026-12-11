# Gotchas & Tuning

When DDP gives a speedup and when it does not, the tools for the common special cases, and the list of things that go wrong.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## Does it scale?

DDP adds one cost to every step: sending all the gradients. Whether that matters depends on how much **compute** a step has compared to how many **bytes of gradient** it sends. The benchmark below trains two very different models on 1, 2 and 4 GPUs, with the data already on the GPU so that only the training step is timed.

```python
# bench_ddp.py    run with:  torchrun --nproc-per-node=N bench_ddp.py [--model mlp]      N = 1, 2, 4
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend="nccl")
rank, world_size = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

batch = 128  # per rank
if "mlp" in sys.argv:  # little compute, 76M parameters: a lot of gradient to send per step
    model = nn.Sequential(nn.Linear(1024, 8192), nn.ReLU(), nn.Linear(8192, 8192), nn.ReLU(), nn.Linear(8192, 10))
    x = torch.randn(batch, 1024, device="cuda")
else:                  # a lot of compute, 0.4M parameters: almost nothing to send
    def conv(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))
    model = nn.Sequential(conv(3, 64), conv(64, 128), conv(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
    x = torch.randn(batch, 3, 64, 64, device="cuda")
y = torch.randint(0, 10, (batch,), device="cuda")  # the data already lives on the GPU: this times the training step only

ddp_model = DDP(model.cuda())
optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.01, momentum=0.9)


def step():
    optimizer.zero_grad()
    F.cross_entropy(ddp_model(x), y).backward()
    optimizer.step()


for _ in range(10):  # warm-up
    step()
torch.cuda.synchronize()
dist.barrier()
steps = 50
t0 = time.perf_counter()
for _ in range(steps):
    step()
torch.cuda.synchronize()
dist.barrier()
dt = time.perf_counter() - t0

if rank == 0:
    millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[rank 0] {world_size} GPU(s), {millions:.1f}M parameters: {steps * batch * world_size / dt:,.0f} samples/s, {dt / steps * 1000:.1f} ms per step")
dist.destroy_process_group()
```

A small convnet, 0.4M parameters:

```text
[rank 0] 1 GPU(s), 0.4M parameters: 3,320 samples/s, 38.6 ms per step
[rank 0] 2 GPU(s), 0.4M parameters: 6,532 samples/s, 39.2 ms per step
[rank 0] 4 GPU(s), 0.4M parameters: 12,996 samples/s, 39.4 ms per step
```

A wide MLP, 75.6M parameters:

```text
[rank 0] 1 GPU(s), 75.6M parameters: 4,828 samples/s, 26.5 ms per step
[rank 0] 2 GPU(s), 75.6M parameters: 2,532 samples/s, 101.1 ms per step
[rank 0] 4 GPU(s), 75.6M parameters: 4,396 samples/s, 116.5 ms per step
```

| | Convnet | Wide MLP |
|---|---|---|
| Gradient sent per step | 1.5 MB | 302 MB |
| Step time, 1 GPU → 4 GPUs | 38.6 → 39.4 ms | 26.5 → 116.5 ms |
| Throughput on 4 GPUs vs 1 | **3.9x** | **0.9x** (slower than one GPU) |

- **The convnet scales almost perfectly.** Its step is all compute, and there is almost nothing to send.
- **The MLP gets slower.** Each step sends 302 MB of gradients between cards that have no fast link to each other (a T4 has no NVLink), and that takes longer than the step's compute.

What to do when the network is the bottleneck:

- **More compute per sync.** A larger batch per rank makes each step do more work for the same bytes sent.
- **Sync less often**: [gradient accumulation with `no_sync`](#gradient-accumulation).
- **Faster links.** The time to send depends on how the GPUs are connected (NVLink between cards, InfiniBand between machines). These numbers are for 4 T4s in one machine. Measure on your own hardware.

> [!TIP]
> Always run this kind of 1-vs-N benchmark before a long job. "4 GPUs" is not automatically "4x faster".

---

## Gradient accumulation

Plain [gradient accumulation](../../02-training-techniques/05-gradient-accumulation.md) works under DDP, but it averages over the ranks on **every** backward, and only the last one before `optimizer.step()` is needed. `no_sync()` skips the others:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Linear(3, 1).to(device)
ddp_model = DDP(model)

torch.manual_seed(100 + rank)
batches = [(torch.randn(8, 3, device=device), torch.randn(8, 1, device=device)) for _ in range(2)]
fmt = lambda t: [round(v, 3) for v in t.flatten().tolist()]

with ddp_model.no_sync():  # forward AND backward inside: no communication, the gradient stays local
    x, y = batches[0]
    (F.mse_loss(ddp_model(x), y) / 2).backward()
local = fmt(model.weight.grad)

x, y = batches[1]
(F.mse_loss(ddp_model(x), y) / 2).backward()  # outside: this backward syncs everything accumulated so far

show("inside no_sync", local, "-> after the last backward", fmt(model.weight.grad))
# [rank 0] inside no_sync [0.375, 1.544, -0.35] -> after the last backward [0.293, 0.52, -1.352]
# [rank 1] inside no_sync [0.501, 0.233, -0.69] -> after the last backward [0.293, 0.52, -1.352]
# [rank 2] inside no_sync [-0.217, -0.298, -1.103] -> after the last backward [0.293, 0.52, -1.352]
# [rank 3] inside no_sync [0.979, -0.029, -0.9] -> after the last backward [0.293, 0.52, -1.352]
```

Inside `no_sync` the gradients stayed local and different. The backward outside it sent everything that had accumulated.

In a training loop, with `accum_steps = 4`:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
ddp_model = DDP(model)
optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

torch.manual_seed(100 + rank)
batches = [(torch.randn(32, 20, device=device), torch.randint(0, 2, (32,), device=device)) for _ in range(8)]
accum_steps = 4

optimizer.zero_grad()
for i, (x, y) in enumerate(batches):
    if (i + 1) % accum_steps == 0:
        (F.cross_entropy(ddp_model(x), y) / accum_steps).backward()  # the last one of the group: syncs
        optimizer.step()
        optimizer.zero_grad()
    else:
        with ddp_model.no_sync():
            (F.cross_entropy(ddp_model(x), y) / accum_steps).backward()  # local only

checksum = sum(p.double().sum().item() for p in model.parameters())
show(f"8 batches, 2 optimizer steps, 2 syncs | sum of all weights {checksum:.6f}")
# [rank 0] 8 batches, 2 optimizer steps, 2 syncs | sum of all weights -2.958350
# [rank 1] 8 batches, 2 optimizer steps, 2 syncs | sum of all weights -2.958350
# [rank 2] 8 batches, 2 optimizer steps, 2 syncs | sum of all weights -2.958350
# [rank 3] 8 batches, 2 optimizer steps, 2 syncs | sum of all weights -2.958350
```

> [!WARNING]
> **The forward pass must be inside the `with` block too.** DDP decides at forward time whether the coming backward will sync. With only `backward()` inside the block, the gradients are still sent.

The 8 batches here split into full groups. When they do not, the last batch must sync and step too, and its group is short: see [The leftover group](../../02-training-techniques/05-gradient-accumulation.md#the-leftover-group), and [Usage](./02-usage.md#with-gradient-accumulation-too) for a loop that handles it.

---

## BatchNorm

Under DDP a plain `BatchNorm` layer normalises with the statistics of the **local** batch, and its running statistics end up being rank 0's (shown in [How It Works](./01-how-it-works.md#buffers-are-different)). `SyncBatchNorm` computes the statistics over the batches of **all** ranks:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
model = nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)  # swap every BatchNorm, before wrapping
ddp_model = DDP(model)

torch.manual_seed(100 + rank)
x = torch.randn(16, 4, device=device) + rank  # every rank sees data with a different mean
ddp_model(x)

show(type(model[1]).__name__, f"running_mean after one forward {model[1].running_mean[0].item():+.4f}")
# [rank 0] SyncBatchNorm running_mean after one forward -0.0600
# [rank 1] SyncBatchNorm running_mean after one forward -0.0600
# [rank 2] SyncBatchNorm running_mean after one forward -0.0600
# [rank 3] SyncBatchNorm running_mean after one forward -0.0600
```

Every rank now has the same running mean, computed from all 64 samples.

- Convert **before** wrapping in DDP. `convert_sync_batchnorm` replaces every BatchNorm layer in the model.
- It needs a GPU. On CPU the DDP constructor raises `ValueError: SyncBatchNorm layers only work with GPU modules`.
- It adds communication to every forward and backward of every such layer. Use it when the batch per GPU is small (detection, segmentation, video). With a large batch per GPU, plain BatchNorm is fine.
- Models with LayerNorm or GroupNorm have no such problem: those do not look across the batch.

---

## Unused parameters

DDP waits for the gradient of **every** parameter before it finishes a step. A parameter that takes no part in the loss never gets one:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4)
        self.head_a = nn.Linear(4, 1)
        self.head_b = nn.Linear(4, 1)  # never used in forward: it never gets a gradient

    def forward(self, x):
        return self.head_a(self.body(x))


x = torch.randn(8, 4, device=device)

ddp_model = DDP(TwoHeads().to(device))
try:
    for _ in range(2):
        ddp_model(x).sum().backward()
except RuntimeError as e:
    if rank == 0:
        show("RuntimeError:", str(e)[:176], "...")

ddp_model = DDP(TwoHeads().to(device), find_unused_parameters=True)
for _ in range(2):
    ddp_model(x).sum().backward()
if rank == 0:
    show("with find_unused_parameters=True: ok, head_b.weight.grad is", ddp_model.module.head_b.weight.grad)
# [rank 0] RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. ...
# [rank 0] with find_unused_parameters=True: ok, head_b.weight.grad is None
```

The error only appears at the **second** forward, when DDP notices that the previous step never completed.

| Fix | Cost |
|---|---|
| Remove the parameter, or make it part of the loss | none. The best fix when the parameter is simply dead |
| `find_unused_parameters=True` | DDP walks the autograd graph after every forward to see what was used. Slower |
| `static_graph=True` | for models where the set of used parameters never changes. DDP works it out once (from the docstring, not run here) |

Which parameters are unused must be the same on every rank. A model that takes a different branch on different ranks sends different sets of gradients, and the ranks hang or fail.

---

## Constructor arguments

From the 2.15 docstring. The first group is the one that matters in practice.

| Argument | Default | What it does |
|---|---|---|
| `find_unused_parameters` | `False` | see [above](#unused-parameters) |
| `static_graph` | `False` | promise that the graph and the used parameters never change. Also what makes several rounds of activation checkpointing per layer work |
| `bucket_cap_mb` | 25 | size of a gradient bucket in MiB. See [the buckets](./01-how-it-works.md#when-the-gradients-are-sent) |
| `gradient_as_bucket_view` | `False` | make `.grad` a view into the bucket instead of a copy. Saves memory equal to the size of the gradients |
| `process_group` | the world | sync only inside this group |
| `init_sync` | `True` | send rank 0's weights to everyone in the constructor. With `False` you must guarantee equal weights yourself |
| `forward_sync_buffers` | `True` | send rank 0's buffers at every forward. Replaces `broadcast_buffers`, deprecated since 2.13 |
| `skip_all_reduce_unused_params` | `False` | do not send unused parameters at all. They must be the same ones on every rank for the whole run |
| `batched_grad_copy` | `False` | copy gradients into a bucket in one batched op. Helps models with very many small parameters |
| `lazy_bucket_allocation` | `False` | allocate buckets only when needed and free them after backward |

---

## Gotchas

- **`.to(device)` first, then `DDP(model)`.** The wrapper takes the device from the module.
- **Save and call custom methods through `ddp_model.module`.** See [Usage](./02-usage.md#saving-and-loading).
- **A loss with `reduction="sum"` is not equivalent.** DDP averages over ranks, so the gradient is `world_size` times smaller than one process would get for the summed loss on the big batch. With the usual `mean` it is exact.
- **Change the weights the same way on every rank.** Nothing re-sends them after the constructor. A weight edited on rank 0 only stays different forever.
- **The same parameters, in the same order, on every rank.** Do not add or remove parameters after wrapping, and do not build the model differently per rank.
- **Every rank must run the same number of training steps.** A rank that runs out of batches early leaves the others waiting inside `backward()`. See [Data & Evaluation](./03-data-and-evaluation.md#when-the-size-does-not-divide).
- **The same random numbers on every rank.** With one global seed, every rank draws the same dropout masks and the same augmentations. Seed with `seed + rank` after the model is built if that matters. The weights are synced by the constructor anyway.
- **Activation checkpointing:** use `use_reentrant=False`, which works with DDP without limits. The old reentrant version only works without unused parameters and with each layer checkpointed once. ([Activation checkpointing notes](../../02-training-techniques/04-activation-checkpointing/intro.md).)
- **When one rank crashes, the others are killed.** The real error is in the output of the rank that failed first. `torchrun` prints it under "Root Cause".
- **DDP is not `nn.DataParallel`.** That older class uses one process and threads, and is slower. Use DDP even on a single machine.
- **It does not save memory.** Every rank has the full model, gradients and optimizer state, plus the buckets. For that, see [FSDP2](../05-fsdp2/intro.md), where both are [measured side by side](../05-fsdp2/01-how-it-works.md#measured-memory-against-ddp).
