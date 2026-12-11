# Dataset & DataLoader

Two separate jobs:

- A **`Dataset`** knows how to produce **one sample**.
- A **`DataLoader`** turns samples into **batches**: it picks the order, loads samples (in worker processes if you want), stacks them, and hands the batch to the training loop.

```python
loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

for x, y in loader:
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
```

| | Map-style `Dataset` | `IterableDataset` |
|---|---|---|
| You write | `__getitem__(i)` and `__len__()` | `__iter__()` |
| Access | random: "give me sample 4217" | sequential: "give me the next one" |
| Shuffling, samplers | done by the `DataLoader` | your job, inside `__iter__` |
| `len(loader)` | works | fails, unless you define `__len__` |
| With `num_workers > 0` | just works | every worker repeats the whole stream unless you split it |
| Use when | data has a known size and cheap random access | data is a stream, too big to index, or read from remote shards |

Everything on this page runs on CPU. Outputs: torch 2.15, Linux (workers start with `fork`).

---

## Setup

```python
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info
```

---

## Datasets

### Map-style

A class with `__len__` and `__getitem__`. The `DataLoader` asks for samples by index, so it can shuffle, sample and split work between workers by itself.

```python
class Squares(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor(i), torch.tensor(i * i)


ds = Squares(10)
print(len(ds), ds[3])  # 10 (tensor(3), tensor(9))
```

- Return **one sample**, without a batch dimension. The loader adds it.
- A sample can be a tensor, a tuple, a dict, or a nesting of those.
- Do the cheap setup in `__init__` (a list of file paths) and the expensive work in `__getitem__` (open, decode, augment). That is the part the workers run in parallel.

This is the default choice: image folders, tabular data, a fine-tuning set, anything with a known number of samples.

### Iterable-style

A class with `__iter__`. The `DataLoader` just calls `next()` on it. There are no indices, so there is no sampler.

```python
class Count(IterableDataset):
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield torch.tensor(i)


print([b.tolist() for b in DataLoader(Count(10), batch_size=4)])
# [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]

DataLoader(Count(10), batch_size=4, shuffle=True)
# ValueError: DataLoader with IterableDataset: expected unspecified shuffle option, but got shuffle=True

len(DataLoader(Count(10), batch_size=4))
# TypeError: object of type 'Count' has no len()
```

Use it when random access is impossible or too slow: a stream (a queue, a log, a database cursor), or a dataset stored as many large shard files in object storage, where you want to read each shard front to back.

Shuffling an iterable dataset is approximate and you do it yourself: shuffle the **order of the shards** every epoch, and keep a **shuffle buffer** of a few thousand samples from which you yield a random one.

### Ready-made datasets and helpers

All map-style, except `ChainDataset`.

| | What it does |
|---|---|
| `TensorDataset(x, y)` | sample `i` is `(x[i], y[i])`. For data that is already tensors in memory |
| `Subset(ds, indices)` | a view of `ds` with only these indices |
| `random_split(ds, [0.8, 0.2], generator=g)` | random, non-overlapping `Subset`s. Takes lengths or fractions |
| `ConcatDataset([a, b])` | `a` followed by `b` |
| `StackDataset(a, b)` | sample `i` is `(a[i], b[i])` |
| `ChainDataset([a, b])` | `ConcatDataset` for iterable datasets |

```python
from torch.utils.data import ConcatDataset, Subset, TensorDataset, random_split

x = torch.arange(10.0)
td = TensorDataset(x, x * 2)
print(td[3])  # (tensor(3.), tensor(6.))

train, val = random_split(td, [0.8, 0.2], generator=torch.Generator().manual_seed(0))
print(len(train), len(val), val.indices)  # 8 2 [6, 2]

print(len(Subset(td, [0, 1, 2])), len(ConcatDataset([td, td])))  # 3 20
```

Pass a seeded `generator` to `random_split`. Otherwise the split changes on every run, and a resumed run validates on samples it trained on.

---

## Which one is used for LLM training

Both. It depends on the size of the data, not on the model.

| Stage | Data | Usual choice |
|---|---|---|
| Pretraining, fits on local disk | one flat array of token ids in a binary file (nanoGPT's `train.bin`) | map-style over a `np.memmap`: sample `i` is the window of tokens starting at `i` |
| Pretraining, web scale | thousands of shards of tokenized text in object storage | iterable / streaming: WebDataset, Hugging Face `datasets` with `streaming=True`, `litdata.StreamingDataset` |
| Fine-tuning, evaluation | thousands to millions of examples of different lengths | map-style, with a `collate_fn` that pads (see [below](#collate_fn)) |

What the two pretraining rows have in common:

- **Tokenize once, offline.** The dataset reads token ids, it never runs the tokenizer in the training loop.
- **A sample is a fixed-length window**, `block_size + 1` tokens. The input is the first `block_size`, the target is the same tokens shifted by one. Every sample has the same length, so there is no padding.
- **Documents are concatenated** with an end-of-text token between them. A window may cross a document boundary.

The map-style version:

```python
np.arange(1000, dtype=np.uint16).tofile("tokens.bin")  # stand-in for a tokenized corpus


class TokenWindows(Dataset):
    def __init__(self, path, block_size):
        self.path, self.block_size = path, block_size
        self.n = len(np.memmap(path, dtype=np.uint16, mode="r"))
        self.tokens = None  # opened on first use, so every worker opens its own

    def __len__(self):
        return self.n - self.block_size

    def __getitem__(self, i):
        if self.tokens is None:
            self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        chunk = torch.from_numpy(self.tokens[i : i + self.block_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]  # input, and the same tokens shifted by one


ds = TokenWindows("tokens.bin", block_size=8)
loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=2, generator=torch.Generator().manual_seed(0))
x, y = next(iter(loader))

print(len(ds), x.shape, y.shape)  # 992 torch.Size([2, 8]) torch.Size([2, 8])
print(x[0].tolist())  # [821, 822, 823, 824, 825, 826, 827, 828]
print(y[0].tolist())  # [822, 823, 824, 825, 826, 827, 828, 829]
```

- `np.memmap` does not load the file. The OS reads only the pages a window touches, so a 100 GB file works on a machine with 16 GB of RAM.
- `uint16` is enough for a vocabulary up to 65,535 (GPT-2 has 50,257). The cast to `int64` is for `nn.Embedding` and the loss.

The streaming version reads shards front to back and gives each worker its own shards:

```python
for s in range(4):  # 4 small shards. Shard s holds the tokens 100*s .. 100*s + 39
    (np.arange(40, dtype=np.uint16) + 100 * s).tofile(f"shard_{s}.bin")


class TokenStream(IterableDataset):
    def __init__(self, shards, block_size):
        self.shards, self.block_size = shards, block_size

    def __iter__(self):
        info = get_worker_info()
        shards = self.shards if info is None else self.shards[info.id :: info.num_workers]
        for path in shards:
            tokens = np.memmap(path, dtype=np.uint16, mode="r")
            for i in range(0, len(tokens) - self.block_size, self.block_size):
                chunk = torch.from_numpy(tokens[i : i + self.block_size + 1].astype(np.int64))
                yield chunk[:-1], chunk[1:]


stream = TokenStream([f"shard_{s}.bin" for s in range(4)], block_size=8)
for x, y in DataLoader(stream, batch_size=4, num_workers=2):
    print(x[:, 0].tolist())  # the first token of each window in the batch
# [0, 8, 16, 24]
# [100, 108, 116, 124]
# [200, 208, 216, 224]
# [300, 308, 316, 324]
```

Worker 0 reads shards 0 and 2, worker 1 reads shards 1 and 3. A real one also shuffles the shard list every epoch, uses a shuffle buffer, and under DDP splits the shards by rank first and by worker second. The streaming libraries in the table do all of that for you.

---

## DataLoader

### What it does

```text
sampler          picks the order of indices         3, 7, 5, 2, 0, 8, ...
batch_sampler    groups them                        [3, 7, 5, 2], [0, 8, 1, 6], ...
workers          fetch the samples                  dataset[3], dataset[7], dataset[5], dataset[2]
collate_fn       stacks them into one batch         tensor of shape (4, ...)
pin_memory       copies the batch to pinned RAM     (optional)
                 -> your training loop
```

For an `IterableDataset` the first two steps do not exist: the loader takes the next `batch_size` items from the stream.

```python
ds = Squares(10)
loader = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0))

for i, sq in loader:
    print(i.tolist(), sq.tolist())
# [3, 7, 5, 2] [9, 49, 25, 4]
# [0, 8, 1, 6] [0, 64, 1, 36]
# [9, 4] [81, 16]

print(len(loader), len(DataLoader(ds, batch_size=4, drop_last=True)))  # 3 2
```

`len(loader)` is the number of **batches**, not samples.

### The arguments

| Argument | Default | What it does |
|---|---|---|
| `batch_size` | `1` | samples per batch. `None` turns batching off: you get single samples (or batches the dataset built itself) |
| `shuffle` | `False` | a new random order every epoch. Map-style only |
| `sampler` | `None` | your own order of indices. Cannot be combined with `shuffle` |
| `batch_sampler` | `None` | yields whole lists of indices. Cannot be combined with `batch_size`, `shuffle`, `sampler`, `drop_last` |
| `num_workers` | `0` | processes that load data. `0` loads in the main process |
| `collate_fn` | `default_collate` | turns a list of samples into a batch |
| `pin_memory` | `False` | puts the batch in page-locked RAM, for faster copies to the GPU |
| `drop_last` | `False` | drops the last batch if it is smaller than `batch_size` |
| `persistent_workers` | `False` | keeps the workers alive between epochs |
| `prefetch_factor` | `2` with workers | batches each worker loads ahead |
| `worker_init_fn` | `None` | a function run once in every worker when it starts, with the worker id |
| `generator` | `None` | the RNG for shuffling and for the workers' base seed |
| `timeout` | `0` | seconds to wait for a batch from a worker before raising. `0` waits forever |
| `multiprocessing_context` | `None` | how workers start: `"fork"`, `"spawn"`, `"forkserver"` |
| `in_order` | `True` | return batches in sampler order. `False` returns whichever is ready first, so one slow sample does not stall the loop, but the order is no longer reproducible |

A typical training loader and a typical validation loader:

```python
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=True,
                          num_workers=8, pin_memory=True, persistent_workers=True)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, drop_last=False,
                        num_workers=8, pin_memory=True)
```

- **Train: `shuffle=True, drop_last=True`.** A tiny last batch gives a noisy gradient and breaks BatchNorm when it has one sample.
- **Validation: `shuffle=False, drop_last=False`.** Every sample must count exactly once. The batch can be larger, since no activations are kept for backward.

### Samplers

A sampler yields indices. `shuffle` is only a shortcut that picks one:

```python
from torch.utils.data import BatchSampler, SequentialSampler

print(type(DataLoader(ds).sampler).__name__)                # SequentialSampler
print(type(DataLoader(ds, shuffle=True).sampler).__name__)  # RandomSampler
print(type(DataLoader(ds).batch_sampler).__name__)          # BatchSampler

print(list(BatchSampler(SequentialSampler(ds), batch_size=4, drop_last=False)))
# [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
```

| Sampler | Order | Use for |
|---|---|---|
| `SequentialSampler` | 0, 1, 2, ... | validation (`shuffle=False`) |
| `RandomSampler` | a random permutation, new every epoch | training (`shuffle=True`) |
| `SubsetRandomSampler(indices)` | a random permutation of these indices | a train/val split without making `Subset`s |
| `WeightedRandomSampler(weights, num_samples)` | draws index `i` with probability proportional to `weights[i]` | class imbalance |
| `DistributedSampler` | every `world_size`-th index, per rank | DDP, see [Data & Evaluation](../03-distributed-training/03-ddp/03-data-and-evaluation.md) |
| a custom `batch_sampler` | whole batches | batches of similar sequence length (less padding), or batches by token count |

`WeightedRandomSampler` for a dataset with 9 samples of class 0 and 1 of class 1. Weight every sample by one over the size of its class:

```python
from torch.utils.data import WeightedRandomSampler

labels = torch.tensor([0] * 9 + [1])
weights = 1.0 / torch.bincount(labels)[labels].float()  # 1/9 for class 0, 1 for class 1

sampler = WeightedRandomSampler(weights, num_samples=1000, replacement=True,
                                generator=torch.Generator().manual_seed(0))
print(torch.bincount(labels[list(sampler)]).tolist())  # [500, 500]
```

### `collate_fn`

It gets a **list of samples** and returns **one batch**. The default, `default_collate`, stacks tensors along a new first dimension, turns numbers into tensors, and keeps the structure of tuples and dicts:

```python
from torch.utils.data import default_collate

print(default_collate([{"x": torch.ones(2), "y": 1}, {"x": torch.zeros(2), "y": 0}]))
# {'x': tensor([[1., 1.],
#               [0., 0.]]), 'y': tensor([1, 0])}
```

It cannot stack tensors of different sizes. That is when you write your own, most often to pad text:

```python
from torch.nn.utils.rnn import pad_sequence

seqs = [torch.tensor([1, 2, 3]), torch.tensor([4]), torch.tensor([5, 6])]  # a list is a valid map-style dataset

default_collate(seqs)
# RuntimeError: stack expects each tensor to be equal size, but got [3] at entry 0 and [1] at entry 1


def pad_collate(batch):
    ids = pad_sequence(batch, batch_first=True, padding_value=0)
    return {"input_ids": ids, "attention_mask": (ids != 0).long()}


for batch in DataLoader(seqs, batch_size=3, collate_fn=pad_collate):
    print(batch)
# {'input_ids': tensor([[1, 2, 3],
#                       [4, 0, 0],
#                       [5, 6, 0]]),
#  'attention_mask': tensor([[1, 1, 1],
#                            [1, 0, 0],
#                            [1, 1, 0]])}
```

- This pads to the longest sequence **in the batch**, not in the dataset. That is called dynamic padding, and it is why padding belongs in `collate_fn` and not in `__getitem__`.
- With workers, `collate_fn` runs inside the worker, so heavy work there is parallel too.

### `num_workers`

- `0`: the main process loads the data, between training steps. The GPU waits while it does.
- `N > 0`: `N` worker **processes** (not threads, because of the GIL). Each one gets a copy of the dataset, receives lists of indices, and sends back finished batches through a queue.

```python
class WhoAmI(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, i):
        info = get_worker_info()  # None in the main process
        return i, (-1 if info is None else info.id)


for i, worker_id in DataLoader(WhoAmI(), batch_size=2, num_workers=2):
    print(i.tolist(), worker_id.tolist())
# [0, 1] [0, 0]
# [2, 3] [1, 1]
# [4, 5] [0, 0]
# [6, 7] [1, 1]
```

A whole batch is built by one worker, the workers take turns, and the batches come back in order.

The speedup, with a dataset that takes 10 ms per sample (64 samples):

```python
class Slow(Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        time.sleep(0.01)
        return torch.tensor(i)


for n in (0, 2, 4, 8):
    start = time.perf_counter()
    for _ in DataLoader(Slow(), batch_size=8, num_workers=n):
        pass
    print(n, round(time.perf_counter() - start, 2))
# 0 0.67
# 2 0.38
# 4 0.23
# 8 0.24
```

More workers stop helping at some point: starting them costs time, and each one uses RAM and a CPU core.

**How many?** Start around the number of CPU cores per GPU (4 to 8 is common) and measure. If the GPU utilisation is low and the CPU cores are busy, data loading is the bottleneck: add workers or make `__getitem__` cheaper. Asking for more workers than cores gives a warning (`This DataLoader will create 64 worker processes in total. Our suggested max number of worker in current system is 16 ...`).

**`prefetch_factor`**: each worker keeps this many batches loaded ahead, so `num_workers * prefetch_factor` batches sit in memory. Lower it when batches are huge.

**`persistent_workers=True`**: by default the workers are killed at the end of every epoch and started again at the next one. Keeping them saves that start-up time, which matters with short epochs or a slow `__init__`:

```python
for persistent in (False, True):
    loader = DataLoader(Slow(), batch_size=8, num_workers=4, persistent_workers=persistent)
    times = []
    for epoch in range(3):
        start = time.perf_counter()
        for _ in loader:
            pass
        times.append(round(time.perf_counter() - start, 2))
    print(persistent, times)
# False [0.26, 0.27, 0.26]
# True [0.24, 0.18, 0.17]
```

### `pin_memory`

Normal ("pageable") RAM can be moved or swapped out by the OS. To copy from it to the GPU, the driver first copies the data into a page-locked staging area. **Pinned** (page-locked) memory cannot be moved, so the GPU can read it directly.

```python
loader = DataLoader(dataset, batch_size=64, pin_memory=True)

for x, y in loader:
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
```

Needs a GPU, not run here.

- `pin_memory=True` makes the loader copy every batch into pinned memory (in a background thread) before giving it to you.
- `non_blocking=True` then makes `.to(device)` return at once, with the copy running in the background while Python goes on. It only has this effect when the source is pinned.
- Use both when training on a GPU. The gain is small for small batches and clear for large ones (images, video).
- Pinned memory is real RAM that cannot be swapped. Pinning far too much slows the whole machine down.
- Without a GPU it does nothing and warns: `'pin_memory' argument is set as true but no accelerator is found, then device pinned memory won't be used.`
- It pins tensors inside tuples, lists and dicts. A batch that is your own class needs a `pin_memory()` method.

---

## Gotchas

### An `IterableDataset` with workers repeats the data

Every worker gets its own copy of the dataset and runs the whole `__iter__`:

```python
print(sorted(b.item() for b in DataLoader(Count(6), batch_size=None, num_workers=2)))
# [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
```

Nothing fails. The epoch is just `num_workers` times too long. Split the work with `get_worker_info()`:

```python
class ShardedCount(IterableDataset):
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        info = get_worker_info()
        worker_id, num_workers = (0, 1) if info is None else (info.id, info.num_workers)
        for i in range(worker_id, self.n, num_workers):  # every num_workers-th item
            yield torch.tensor(i)


print([b.tolist() for b in DataLoader(ShardedCount(6), batch_size=2, num_workers=2)])
# [[0, 2], [1, 3], [4], [5]]
```

Batches are built **per worker**, so each worker can end with its own short batch (`[4]` and `[5]` above), and `drop_last=True` drops one per worker.

Under DDP the same happens one level up: every rank reads the whole stream unless you also split by rank.

### Workers and random numbers

Each worker is seeded with `base_seed + worker_id`, for `torch`, `random` and NumPy. The base seed comes from the main process's RNG (or the loader's `generator`), and a new one is drawn every epoch:

```python
class Rand(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return torch.randint(0, 100, ()).item(), int(np.random.randint(0, 100))


torch.manual_seed(0)
loader = DataLoader(Rand(), batch_size=None, num_workers=2)
print(list(loader))  # [[6, 10], [24, 23], [10, 41], [2, 74]]      epoch 1
print(list(loader))  # [[26, 68], [32, 14], [83, 16], [14, 50]]    epoch 2: different

torch.manual_seed(0)
print(list(DataLoader(Rand(), batch_size=None, num_workers=2)))
# [[6, 10], [24, 23], [10, 41], [2, 74]]                           a new run: the same
```

So augmentations differ between workers and between epochs, and `torch.manual_seed` makes a run repeatable. Three things to know:

- Before torch 1.9, NumPy was **not** reseeded, and every worker produced the same NumPy random numbers. Old code fixes that in `worker_init_fn`. It is no longer needed.
- Other libraries with their own RNG still need a `worker_init_fn`.
- The results depend on `num_workers`. Changing it changes the random numbers.

### More gotchas

- **Memory grows with `num_workers`.** Workers started with `fork` share the dataset's memory with the parent, but reading a Python object changes its reference count, which makes the OS copy that page. A dataset that holds a big Python list of strings or dicts slowly gets copied into every worker. Store such data in a NumPy array, a tensor, or a file on disk (memmap, Arrow).
- **Open files and connections in `__getitem__`, not in `__init__`.** A file handle, HDF5 file, LMDB environment or database connection opened in `__init__` gets shared by all the workers (or cannot be pickled). Open it on first use, as `TokenWindows` does above.
- **Do not create CUDA tensors in a dataset.** Workers return CPU tensors, and the training loop moves the batch. Once the main process has used CUDA, a forked worker cannot use it.
- **`spawn` and `forkserver` pickle the dataset** to send it to the workers. A lambda as `collate_fn` or `worker_init_fn` then fails, and a script needs `if __name__ == "__main__":`. `fork` is the default on Linux up to Python 3.13. macOS and Windows use `spawn`, and Python 3.14 moves Linux to `forkserver`.
- **`batch_size=None` is not `batch_size=1`.** `1` gives batches with a first dimension of size 1. `None` gives the samples as they are. Use it when the dataset already yields whole batches.
- **`shuffle=True` with a `sampler` raises** `ValueError: sampler option is mutually exclusive with shuffle`. The shuffling is then the sampler's job.
- **A worker that crashes gives a vague error** (`DataLoader worker (pid ...) exited unexpectedly`, often the out-of-memory killer or a too-small `/dev/shm` in Docker). Run once with `num_workers=0` to get the real traceback.
- **`num_workers` is per loader and per rank.** A train and a validation loader with 8 workers each, on 4 DDP ranks, is 64 processes.
- **The first batch of an epoch is slow.** The workers have to start and fill the prefetch queue. Do not include it when timing.
