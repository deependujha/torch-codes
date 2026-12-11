# Usage

Turning a single-GPU training script into a DDP one, and the things around it: launching, batch size, saving, mixed precision, gradient accumulation, activation checkpointing.

Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## What changes

| Single GPU | DDP |
|---|---|
| run `python train.py` | run `torchrun --nproc-per-node=4 train.py` |
| | `dist.init_process_group(...)`, pick this rank's GPU |
| `DataLoader(dataset, shuffle=True)` | `DataLoader(dataset, sampler=DistributedSampler(dataset))` |
| | `sampler.set_epoch(epoch)` at the start of every epoch |
| `model` | `ddp_model = DDP(model)` |
| print, log, save | the same, but on **one rank only** |

The training step itself (`zero_grad`, forward, `backward`, `step`) does not change.

---

## A complete script

```python
# train_ddp.py    run with:  torchrun --nproc-per-node=4 train_ddp.py
import os
import tempfile

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler


def main():
    # 1. One process per GPU. torchrun starts them and sets RANK, LOCAL_RANK, WORLD_SIZE.
    use_cuda = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    rank = dist.get_rank()
    if use_cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = "cuda" if use_cuda else "cpu"

    # 2. Data. Every rank builds the same dataset. The sampler gives each rank its own part of it.
    torch.manual_seed(0)
    X = torch.randn(8192, 20)
    y = (X.sum(dim=1) > 0).long()
    dataset = TensorDataset(X, y)
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler, drop_last=True)  # 64 per rank: 256 per step

    # 3. Model. Build it, move it to this rank's device, then wrap it.
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
    ddp_model = DDP(model)
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

    ckpt_path = os.path.join(tempfile.gettempdir(), "ddp_checkpoint.pt")
    for epoch in range(3):
        sampler.set_epoch(epoch)  # a new shuffle every epoch
        ddp_model.train()
        loss_sum = torch.zeros(1, device=device)
        count = torch.zeros(1, device=device)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(ddp_model(xb), yb)
            loss.backward()   # the gradients are averaged over the ranks in here
            optimizer.step()  # every rank takes the same step
            loss_sum += loss.detach() * len(yb)
            count += len(yb)

        # 4. A number over all ranks: add up the pieces, then divide.
        dist.all_reduce(loss_sum)
        dist.all_reduce(count)
        if rank == 0:
            print(f"[rank 0] epoch {epoch}: loss {(loss_sum / count).item():.4f} over {int(count.item())} samples in {len(loader)} steps")
            # 5. Save once, from one rank, without the DDP wrapper.
            torch.save({"model": ddp_model.module.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}, ckpt_path)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
# [rank 0] epoch 0: loss 0.6338 over 8192 samples in 32 steps
# [rank 0] epoch 1: loss 0.4600 over 8192 samples in 32 steps
# [rank 0] epoch 2: loss 0.3109 over 8192 samples in 32 steps
```

1. **Process group.** `torchrun` starts N copies of the script. Each one joins the group and takes the GPU with its `LOCAL_RANK`.
2. **Data.** Every rank builds the same dataset and its own `DataLoader`. The `DistributedSampler` makes rank `r` iterate over a different part of it. `batch_size=64` is **per rank**. More on the next page: [Data & Evaluation](./03-data-and-evaluation.md).
3. **Model.** Move it to the device first, then wrap. The optimizer can be built from `ddp_model.parameters()` or `model.parameters()`: they are the same tensors.
4. **Metrics.** `loss` is this rank's loss. For a number over all ranks, `all_reduce` the sum and the count, then divide. Do not average the per-rank averages unless every rank has the same number of samples.
5. **Saving.** Once, on one rank. The weights are identical everywhere, so one copy is enough.

The script runs unchanged with 1, 2 or 4 processes, on GPU or CPU.

---

## Launching

```sh
torchrun --nproc-per-node=4 train_ddp.py
```

`torchrun` starts the processes, sets `RANK`, `LOCAL_RANK` and `WORLD_SIZE` for each, and stops all of them if one fails. For several machines it takes `--nnodes` and a rendezvous address (see the [torchrun docs](https://docs.pytorch.org/docs/2.15/elastic/run.html); not run here).

---

## Batch size and learning rate

- **`batch_size` in the `DataLoader` is per rank.** The optimizer sees a gradient from `batch_size x world_size` samples. Above: 64 x 4 = 256.
- **Steps per epoch go down by `world_size`.** 8192 samples / 256 = 32 steps, not 128.
- **Use the learning rate (and warmup, schedule length) of the effective batch size.** Moving a single-GPU recipe with batch 64 to 4 GPUs gives two choices:

| Choice | Per-rank batch | Effective batch | Learning rate | Result |
|---|---|---|---|---|
| keep the recipe | 16 | 64 | unchanged | the same training, about 4x faster per epoch |
| keep the per-rank batch | 64 | 256 | retune (usually higher) | a different recipe: 4x fewer, less noisy steps |

A scheduler sized in steps (`OneCycleLR(total_steps=...)`) must use the new, smaller number of steps: `epochs * len(loader)` is already right, because `len(loader)` is per rank.

---

## Saving and loading

```python
import os
import tempfile

from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
ddp_model = DDP(model)

if rank == 0:
    show("ddp_model.state_dict()       ", list(ddp_model.state_dict())[:2])
    show("ddp_model.module.state_dict()", list(ddp_model.module.state_dict())[:2])

path = os.path.join(tempfile.gettempdir(), "ddp_demo.pt")
if rank == 0:  # one writer
    torch.save(ddp_model.module.state_dict(), path)
dist.barrier()  # the others wait here until the file exists

fresh = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
state = torch.load(path, map_location=device)  # onto THIS rank's device, not the one it was saved from
fresh.load_state_dict(state)                   # into the plain model, before wrapping it
resumed = DDP(fresh)
show("loaded onto", next(resumed.parameters()).device)
# [rank 0] ddp_model.state_dict()        ['module.0.weight', 'module.0.bias']
# [rank 0] ddp_model.module.state_dict() ['0.weight', '0.bias']
# [rank 0] loaded onto cuda:0
# [rank 1] loaded onto cuda:1
# [rank 2] loaded onto cuda:2
# [rank 3] loaded onto cuda:3
```

- **Save `ddp_model.module.state_dict()`,** not `ddp_model.state_dict()`. The wrapper adds a `module.` prefix to every key, and a checkpoint with that prefix does not load into a plain model. (For a checkpoint that already has it: `torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")`.)
- **Save on one rank.** Four ranks writing the same file at the same time can corrupt it.
- **`map_location=device` when loading.** A tensor saved from `cuda:0` loads back onto `cuda:0` by default, on every rank, and GPU 0 fills up.
- **Load into the plain model, then wrap.** The constructor would overwrite the other ranks with rank 0's weights anyway, but the optimizer state is not synced by anyone: every rank must load it.
- **`dist.barrier()`** when ranks read a file that another rank writes.

---

## With mixed precision and gradient clipping

Nothing special. The [AMP loop](../../02-training-techniques/01-mixed-precision.md) with its [clipping](../../02-training-techniques/02-gradient-clipping.md#with-amp), around a DDP model:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
ddp_model = DDP(model)
optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler(device)  # one scaler per rank

torch.manual_seed(100 + rank)
for step in range(20):
    x = torch.randn(32, 20, device=device)
    y = torch.randint(0, 2, (32,), device=device)
    optimizer.zero_grad()
    with torch.autocast(device_type=device, dtype=torch.float16):
        loss = F.cross_entropy(ddp_model(x), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()

checksum = sum(p.double().sum().item() for p in model.parameters())
show(f"scale {scaler.get_scale():.0f} | sum of all weights {checksum:.6f}")
# [rank 0] scale 65536 | sum of all weights -3.438019
# [rank 1] scale 65536 | sum of all weights -3.438019
# [rank 2] scale 65536 | sum of all weights -3.438019
# [rank 3] scale 65536 | sum of all weights -3.438019
```

- **One `GradScaler` per rank**, and they stay in step: a scaler decides from the gradients, and the gradients are the same on every rank after `backward()`. The scale factor and the weights are identical on all four ranks above.
- **Clipping needs no communication.** `clip_grad_norm_` runs on the averaged gradient, which every rank has.

---

## Gradient accumulation

[Gradient accumulation](../../02-training-techniques/05-gradient-accumulation.md) is several `backward()` calls before one `optimizer.step()`. The gradients add up in `.grad`.

It works under DDP with no changes. But DDP sends the gradients inside **every** `backward()`, and only the optimizer step needs them to be averaged. With `accum_steps = 4` that is 4 sends per step where 1 is enough:

```text
                    batch 1     batch 2     batch 3     batch 4
plain               backward    backward    backward    backward    optimizer.step()
                    + send      + send      + send      + send                         4 sends

with no_sync()      backward    backward    backward    backward    optimizer.step()
                    (local)     (local)     (local)     + send                         1 send
```

Both rows give the same gradient. Averaging over the ranks and adding up over the batches can be done in either order: each rank can first add up its own 4 gradients, and the ranks average the totals once.

### `no_sync()`

`ddp_model.no_sync()` is a `with` block. A forward and backward inside it send nothing: the gradient stays on the rank, in `.grad`, like in a single-GPU run. The first backward **outside** the block sends whatever is in `.grad` by then, which is everything accumulated, not only the last batch.

Two batches, done both ways. Output of this snippet: 4 CPU processes (`gloo`), torch 2.15.

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Linear(3, 1).to(device)
ddp_model = DDP(model)

torch.manual_seed(100 + rank)  # every rank has its own two batches
x1, y1 = torch.randn(8, 3, device=device), torch.randn(8, 1, device=device)
x2, y2 = torch.randn(8, 3, device=device), torch.randn(8, 1, device=device)


def grad():
    return [round(v, 3) for v in model.weight.grad.tolist()[0]]


# A. the plain way: both backwards send
F.mse_loss(ddp_model(x1), y1).backward()
F.mse_loss(ddp_model(x2), y2).backward()
plain = grad()

# B. with no_sync: only the second backward sends
model.zero_grad()
with ddp_model.no_sync():
    F.mse_loss(ddp_model(x1), y1).backward()  # batch 1: nothing is sent
after_1 = grad()
F.mse_loss(ddp_model(x2), y2).backward()      # batch 2: sends .grad, which holds batch 1 + batch 2
after_2 = grad()

show("B after batch 1", after_1, "| B after batch 2", after_2, "| A", plain)
# [rank 0] B after batch 1 [-1.522, 1.812, -1.399] | B after batch 2 [0.132, 1.384, -2.654] | A [0.132, 1.384, -2.654]
# [rank 1] B after batch 1 [0.392, 1.614, -1.253] | B after batch 2 [0.132, 1.384, -2.654] | A [0.132, 1.384, -2.654]
# [rank 2] B after batch 1 [0.78, 0.707, -0.02] | B after batch 2 [0.132, 1.384, -2.654] | A [0.132, 1.384, -2.654]
# [rank 3] B after batch 1 [0.31, 1.336, -0.473] | B after batch 2 [0.132, 1.384, -2.654] | A [0.132, 1.384, -2.654]
```

- **After batch 1** every rank has a different gradient: its own, nothing was sent.
- **After batch 2** every rank has the same gradient, and it is the one the plain way gives. One send instead of two.

> [!WARNING]
> **The forward pass must be inside the `with` block too.** DDP decides at forward time whether the coming backward will send. With only `backward()` inside the block, the gradients are still sent.

### In a training loop

The last batch of every group runs outside `no_sync()` and is followed by the optimizer step. The others run inside. As in single-GPU accumulation, every loss is divided by `accum_steps`.

Output of this snippet: 4x Tesla T4 (`nccl`), torch 2.15.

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

8 batches in groups of 4: 2 sends and 2 optimizer steps, and the weights are identical on every rank.

### With mixed precision and clipping

The same loop with the [AMP and clipping](#with-mixed-precision-and-gradient-clipping) from above. Everything that reads the gradient (unscale, clip, step) waits for the last batch of the group, because only then is the gradient the average over the ranks.

This one also handles a number of batches that does not divide by `accum_steps`: 10 batches leave a group of 2 at the end, and it must send and step too.

Output of this snippet: 4 CPU processes (`gloo`), torch 2.15.

```python
from contextlib import nullcontext

import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
ddp_model = DDP(model)
optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler(device)

torch.manual_seed(100 + rank)
batches = [(torch.randn(32, 20, device=device), torch.randint(0, 2, (32,), device=device)) for _ in range(10)]
accum_steps = 4

optimizer.zero_grad()
for i, (x, y) in enumerate(batches):
    last = (i + 1) % accum_steps == 0 or (i + 1) == len(batches)  # last batch of its group

    with nullcontext() if last else ddp_model.no_sync():  # only the last backward of a group syncs
        with torch.autocast(device_type=device, dtype=torch.float16):
            loss = F.cross_entropy(ddp_model(x), y) / accum_steps
        scaler.scale(loss).backward()

    if last:  # the gradients are now the average over the ranks
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

checksum = sum(p.double().sum().item() for p in model.parameters())
show(f"10 batches, 3 optimizer steps, 3 syncs | sum of all weights {checksum:.6f}")
# [rank 0] 10 batches, 3 optimizer steps, 3 syncs | sum of all weights -3.038351
# [rank 1] 10 batches, 3 optimizer steps, 3 syncs | sum of all weights -3.038351
# [rank 2] 10 batches, 3 optimizer steps, 3 syncs | sum of all weights -3.038351
# [rank 3] 10 batches, 3 optimizer steps, 3 syncs | sum of all weights -3.038351
```

- **`last`** is true on every 4th batch and on the final batch, so the leftover group (here batches 9 and 10) is not lost. Its loss is still divided by `accum_steps`: see [The leftover group](../../02-training-techniques/05-gradient-accumulation.md#the-leftover-group) for the other choice.
- **`nullcontext()`** is a `with` block that does nothing. It lets one `with` line cover both cases: `no_sync()` for the local batches, nothing for the last one.
- **Unscale and clip once per group**, after the send. Before it, the gradient is only this rank's.

### When it is worth it

- `no_sync()` saves **communication**, nothing else. It helps when sending the gradients is a large part of the step: a big model, slow links between the GPUs. See the [measurement](./04-gotchas-and-tuning.md#does-it-scale).
- For a small model on fast links the gain is small. Plain accumulation, without `no_sync()`, is then just as good and simpler.
- Every rank must use the same `accum_steps` and reach the sending backward at the same batch. Otherwise some ranks wait for a send that the others never do.

---

## With activation checkpointing

[Activation checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md) goes inside the model's `forward`, so DDP does not see it. Wrap the model as usual:

Output of this snippet: 4 CPU processes (`gloo`), torch 2.15.

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint


class Net(nn.Module):
    def __init__(self, use_checkpoint):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.stem = nn.Linear(20, 64)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(64, 64), nn.ReLU()) for _ in range(4))
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)  # activations of the block are recomputed in backward
            else:
                x = block(x)
        return self.head(x)


torch.manual_seed(100 + rank)
x = torch.randn(32, 20, device=device)
y = torch.randint(0, 2, (32,), device=device)

sums = {}
for use_checkpoint in (False, True):
    torch.manual_seed(0)
    ddp_model = DDP(Net(use_checkpoint).to(device))  # nothing special in the DDP constructor
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        F.cross_entropy(ddp_model(x), y).backward()
        optimizer.step()
    sums[use_checkpoint] = sum(p.double().sum().item() for p in ddp_model.parameters())

show(f"sum of all weights after 3 steps | plain {sums[False]:.6f} | checkpointed {sums[True]:.6f}")
# [rank 0] sum of all weights after 3 steps | plain 7.779276 | checkpointed 7.779276
# [rank 1] sum of all weights after 3 steps | plain 7.779276 | checkpointed 7.779276
# [rank 2] sum of all weights after 3 steps | plain 7.779276 | checkpointed 7.779276
# [rank 3] sum of all weights after 3 steps | plain 7.779276 | checkpointed 7.779276
```

The same weights with and without checkpointing, on every rank: it changes the memory used, not the result.

- **Use `use_reentrant=False`.** It works with DDP as it is. The old `use_reentrant=True` kind only works when there are no unused parameters and each layer is checkpointed once, unless you set [`static_graph=True`](./04-gotchas-and-tuning.md#static_graph).
- **The saving is per rank.** Every rank holds a full copy of the model and runs its own forward and backward, so each one saves what a single GPU would.
- **The gradients are sent as usual**, during backward. The recomputed forward of a block happens inside that backward and sends nothing.

---

## Reaching the model inside

The wrapper only passes `forward` through. Anything else on your model is reached through `.module`:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class Net(nn.Linear):
    def describe(self):
        return f"Net with {self.in_features} inputs"


ddp_model = DDP(Net(4, 2).to(device))

if rank == 0:
    try:
        ddp_model.describe()
    except AttributeError as e:
        show("AttributeError:", e)
    show(ddp_model.module.describe())
# [rank 0] AttributeError: 'DistributedDataParallel' object has no attribute 'describe'
# [rank 0] Net with 4 inputs
```

With `torch.compile`, wrap first and compile the wrapper: `torch.compile(DDP(model))`.
