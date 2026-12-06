# Distributed Training

Training on more than one GPU. This section starts from the building blocks that every method (DDP, FSDP, tensor parallelism, ...) is made of.

- [Communication Primitives](./01-communication-primitives.md): how processes exchange tensors. `broadcast`, `scatter`, `gather`, `all_gather`, `reduce`, `all_reduce`, `reduce_scatter`, `all_to_all`.
- [DeviceMesh & DTensor](./02-device-mesh-and-dtensor.md): `DeviceMesh` arranges the processes in a grid and manages the groups. `DTensor` is a tensor that knows how it is spread over that grid.

## Setup used by the snippets

A distributed program is **the same script started N times**, once per GPU. Each copy is a separate process with its own number, its **rank**. `torchrun` starts the copies and tells each one its rank:

```sh
torchrun --nproc-per-node=4 script.py
```

Every snippet in this section is the middle of such a script. Put this at the top:

```python
import os

import torch
import torch.distributed as dist

use_cuda = torch.cuda.is_available()
dist.init_process_group(backend="nccl" if use_cuda else "gloo")

rank = dist.get_rank()              # this process: 0 .. world_size - 1
world_size = dist.get_world_size()  # number of processes

if use_cuda:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))  # one GPU per process
device = "cuda" if use_cuda else "cpu"


def show(*args):
    # one string, one write: otherwise the lines of different ranks get mixed up mid-line
    print(f"[rank {rank}] " + " ".join(str(a) for a in args) + "\n", end="", flush=True)
```

and this at the bottom:

```python
dist.barrier()                # wait until every rank got here
dist.destroy_process_group()
```

- **`init_process_group`** connects the processes to each other. Nothing in `torch.distributed` works before it.
- **Backend.** `nccl` is the one for GPUs. `gloo` works on CPU, so every snippet also runs on a laptop without a GPU.
- **`show`** prefixes the rank. The lines of different ranks arrive in any order, and mixed into each other when a line is printed in several writes, so `show` builds one string and writes it once.

> [!NOTE]
> The outputs in this section are from 4 processes on CPU (`gloo`, torch 2.15), sorted by rank to make them readable. With 4 GPUs and `nccl` the values are the same.

The environment variables `torchrun` sets for each process:

| Variable | Meaning |
|---|---|
| `RANK` | this process's number across all machines: `0 .. WORLD_SIZE - 1` |
| `LOCAL_RANK` | its number on this machine: use it to pick the GPU |
| `WORLD_SIZE` | total number of processes |

```python
show(f"of {world_size}, device: {device}")
# [rank 0] of 4, device: cpu
# [rank 1] of 4, device: cpu
# [rank 2] of 4, device: cpu
# [rank 3] of 4, device: cpu
```
