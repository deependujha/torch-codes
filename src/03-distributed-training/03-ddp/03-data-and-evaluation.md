# Data & Evaluation

DDP does nothing with your data. Every rank runs its own `DataLoader`, and it is your job that they do not all read the same samples. `DistributedSampler` does that. Evaluation needs a little more care, because the sampler may hand out some samples twice.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## `DistributedSampler`

```python
sampler = DistributedSampler(dataset, shuffle=True, seed=0, drop_last=False)
loader = DataLoader(dataset, batch_size=64, sampler=sampler)
```

It builds one list of indices for the whole dataset, the same list on every rank, and gives rank `r` every `world_size`-th entry starting at `r`.

<img src="images/distributed_sampler.svg" alt="Three rows. With 16 samples and 4 ranks, rank 0 gets samples 0, 4, 8, 12, rank 1 gets 1, 5, 9, 13, rank 2 gets 2, 6, 10, 14 and rank 3 gets 3, 7, 11, 15. With 10 samples and the default settings, samples 0 and 1 are repeated so that every rank gets 3: rank 2 gets 2, 6, 0 and rank 3 gets 3, 7, 1. With 10 samples and drop_last=True, samples 8 and 9 are dropped and every rank gets 2." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The lists are the outputs of the two snippets below.*

```python
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

dataset = TensorDataset(torch.arange(16))
sampler = DistributedSampler(dataset, shuffle=False)  # it reads the rank and the world size from the process group
loader = DataLoader(dataset, batch_size=2, sampler=sampler)

show([batch[0].tolist() for batch in loader])
# [rank 0] [[0, 4], [8, 12]]
# [rank 1] [[1, 5], [9, 13]]
# [rank 2] [[2, 6], [10, 14]]
# [rank 3] [[3, 7], [11, 15]]
```

- The sampler finds the rank and the world size by itself, from the process group.
- **`shuffle` goes to the sampler, not to the `DataLoader`.** Passing both raises `ValueError: sampler option is mutually exclusive with shuffle`.

### When the size does not divide

Every rank must get the same number of samples. Otherwise one rank would finish its epoch early and the others would wait forever for it in `backward()`.

```python
from torch.utils.data import TensorDataset
from torch.utils.data.distributed import DistributedSampler

dataset = TensorDataset(torch.arange(10))  # 10 samples do not divide by 4 ranks

padded = list(DistributedSampler(dataset, shuffle=False))                   # default: repeat samples until it divides
dropped = list(DistributedSampler(dataset, shuffle=False, drop_last=True))  # or: drop the tail

show("default", padded, "| drop_last=True", dropped)
# [rank 0] default [0, 4, 8] | drop_last=True [0, 4]
# [rank 1] default [1, 5, 9] | drop_last=True [1, 5]
# [rank 2] default [2, 6, 0] | drop_last=True [2, 6]
# [rank 3] default [3, 7, 1] | drop_last=True [3, 7]
```

| | What it does | Use for |
|---|---|---|
| default | repeats samples from the start of the list until it divides (10 becomes 12) | training: a repeated sample does no harm |
| `drop_last=True` | drops the tail until it divides (10 becomes 8) | training, when every sample must count at most once |

The `DataLoader` has its own `drop_last`, which drops the last incomplete **batch**. They are separate settings.

### `set_epoch`

With `shuffle=True` the order depends on `seed + epoch`. The sampler does not know which epoch it is unless you tell it:

```python
from torch.utils.data import TensorDataset
from torch.utils.data.distributed import DistributedSampler

dataset = TensorDataset(torch.arange(16))
sampler = DistributedSampler(dataset, shuffle=True, seed=0)

forgot = [list(sampler) for _ in range(2)]  # two epochs without set_epoch

with_set = []
for epoch in range(2):
    sampler.set_epoch(epoch)
    with_set.append(list(sampler))

show("without set_epoch", forgot, "| with set_epoch", with_set)
# [rank 0] without set_epoch [[12, 11, 2, 4], [12, 11, 2, 4]] | with set_epoch [[12, 11, 2, 4], [5, 11, 1, 10]]
# [rank 1] without set_epoch [[10, 8, 14, 3], [10, 8, 14, 3]] | with set_epoch [[10, 8, 14, 3], [15, 2, 0, 3]]
# [rank 2] without set_epoch [[9, 13, 15, 7], [9, 13, 15, 7]] | with set_epoch [[9, 13, 15, 7], [6, 7, 9, 13]]
# [rank 3] without set_epoch [[6, 5, 0, 1], [6, 5, 0, 1]] | with set_epoch [[6, 5, 0, 1], [4, 12, 8, 14]]
```

> [!WARNING]
> Without `sampler.set_epoch(epoch)` every epoch uses the **same** order. Nothing fails, training is just a bit worse. Call it at the start of every epoch.

The `seed` must be the same on every rank (it is, by default). It is what makes all ranks shuffle the list identically, so that their parts do not overlap.

---

## Evaluation

### The padding counts samples twice

```python
from torch.utils.data import DataLoader, Subset, TensorDataset
from torch.utils.data.distributed import DistributedSampler

val = TensorDataset(torch.arange(10))


def samples_seen(loader):
    seen = torch.tensor([float(sum(len(batch[0]) for batch in loader))], device=device)
    dist.all_reduce(seen)
    return int(seen.item())


padded = DataLoader(val, batch_size=4, sampler=DistributedSampler(val, shuffle=False))
exact = DataLoader(Subset(val, range(rank, len(val), world_size)), batch_size=4)  # every sample once, no padding

show(f"dataset: {len(val)} | DistributedSampler: {samples_seen(padded)} | own split: {samples_seen(exact)} (this rank: {len(exact.dataset)})")
# [rank 0] dataset: 10 | DistributedSampler: 12 | own split: 10 (this rank: 3)
# [rank 1] dataset: 10 | DistributedSampler: 12 | own split: 10 (this rank: 3)
# [rank 2] dataset: 10 | DistributedSampler: 12 | own split: 10 (this rank: 2)
# [rank 3] dataset: 10 | DistributedSampler: 12 | own split: 10 (this rank: 2)
```

With the default sampler the ranks evaluated 12 samples for a dataset of 10. An accuracy computed from that counts two samples twice.

Three ways to deal with it:

| Approach | How | Trade-off |
|---|---|---|
| **Exact split** (above) | give rank `r` the indices `range(r, len(dataset), world_size)` with a `Subset`, no sampler | exact, uses every GPU. Ranks get different counts, which is fine without a backward pass |
| **Rank 0 only** | on rank 0, run a normal `DataLoader` through `ddp_model.module` | simplest, exact, but one GPU does all the work |
| **Ignore it** | keep `DistributedSampler` | off by at most `world_size - 1` samples: nothing for a large validation set |

Uneven counts are only a problem for **training**: there every rank must call `backward()` the same number of times. Evaluation has no collective inside the loop, so each rank can run as many batches as it has. (For training with uneven inputs there is the context manager `ddp_model.join()`. From the docstring, not run here.)

### Adding up a metric

Each rank only sees its own part. Send the **sums**, not the averages:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, TensorDataset

torch.manual_seed(0)
X = torch.randn(1001, 20)  # 1001 samples: does not divide by 4
y = (X.sum(dim=1) > 0).long()
val = TensorDataset(X, y)
ddp_model = DDP(nn.Linear(20, 2).to(device))

loader = DataLoader(Subset(val, range(rank, len(val), world_size)), batch_size=128)  # exact split, no padding

ddp_model.eval()
correct = torch.zeros(1, device=device)
total = torch.zeros(1, device=device)
with torch.no_grad():
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        correct += (ddp_model(xb).argmax(dim=1) == yb).sum()
        total += len(yb)
mine = f"{int(correct.item())}/{int(total.item())}"

dist.all_reduce(correct)  # send the sums, not the averages
dist.all_reduce(total)
show(f"this rank {mine} | all ranks {int(correct.item())}/{int(total.item())} = {(correct / total).item():.4f}")
# [rank 0] this rank 151/251 | all ranks 607/1001 = 0.6064
# [rank 1] this rank 152/250 | all ranks 607/1001 = 0.6064
# [rank 2] this rank 159/250 | all ranks 607/1001 = 0.6064
# [rank 3] this rank 145/250 | all ranks 607/1001 = 0.6064
```

Every rank ends with the same, exact accuracy over all 1001 samples. Averaging the four per-rank accuracies instead is only correct when every rank has the same number of samples.

Call `ddp_model.eval()` and `torch.no_grad()` as usual. For a forward pass that should not touch the process group at all, use `ddp_model.module(x)`.

---

## Gotchas

- **Forgetting the sampler.** Without it every rank reads the whole dataset. An epoch is then `world_size` passes over the data, and if the ranks shuffle with the same seed they even read identical batches, so the "average" gradient is just the gradient of one batch.
- **Forgetting `set_epoch`.** See [above](#set_epoch).
- **`num_workers` is per rank.** 4 ranks with `num_workers=8` start 32 worker processes.
- **Different seeds for the data on different ranks are fine and often wanted** (random augmentation). The sampler's own `seed` is the one that must match.
- **Printing and logging happen on every rank.** Guard them with `if rank == 0:`, or you get every line 4 times.
