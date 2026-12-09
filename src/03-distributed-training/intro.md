# Distributed Training

Training on more than one GPU. The first two pages are the building blocks that every method is made of. Each method after that has its own page with subpages: how it works, how to use it, what goes wrong.

- [Communication Primitives](./01-communication-primitives.md): how processes exchange tensors. `broadcast`, `scatter`, `gather`, `all_gather`, `reduce`, `all_reduce`, `reduce_scatter`, `all_to_all`.
- [DeviceMesh & DTensor](./02-device-mesh-and-dtensor.md): `DeviceMesh` arranges the processes in a grid and manages the groups. `DTensor` is a tensor that knows how it is spread over that grid.
- [DDP](./03-ddp/intro.md): every GPU has a full copy of the model and its own data. The gradients are averaged every step.
- [FSDP1 (`FullyShardedDataParallel`)](./04-fsdp1/intro.md): the older, class-based FSDP API (`FullyShardedDataParallel`), for reading and migrating existing code.
- [FSDP2 (`fully_shard`)](./05-fsdp2/intro.md): like DDP, but no GPU stores the whole model: each parameter is a sharded `DTensor`, gathered just before its layer runs. The current FSDP API.
- [Tensor Parallelism](./06-tensor-parallelism/intro.md): split the weight matrices of each layer over the GPUs.
- [Sequence Parallelism](./07-sequence-parallelism/intro.md): on top of tensor parallelism: also split the activations between the layers, along the sequence.
- [Context Parallelism](./08-context-parallelism/intro.md): split a long sequence over the GPUs for the whole model. Attention runs as a ring.
- [Pipeline Parallelism](./09-pipeline-parallelism/intro.md): split the model by depth into stages, one per GPU, and feed it microbatches.
- [Expert Parallelism](./10-expert-parallelism/intro.md): for mixture-of-experts models: spread the experts over the GPUs and send each token to its expert.

## The methods at a glance

| Method | What is split over the GPUs | What travels between them | Use it when |
|---|---|---|---|
| [DDP](./03-ddp/intro.md) | the batch | gradients, once per step | the model fits on one GPU and you want more samples per second |
| [FSDP](./05-fsdp2/intro.md) | the batch, and the storage of every weight, gradient and optimizer state | each block's weights before it runs, its gradients after | the model with its optimizer state does not fit on one GPU |
| [Tensor parallelism](./06-tensor-parallelism/intro.md) | the weight matrices of each layer | activations, inside every block | a single layer and its activations are too big for one GPU |
| [Sequence parallelism](./07-sequence-parallelism/intro.md) | on top of tensor parallelism: the activations between the layers, along the sequence | the same amount as tensor parallelism | you already use tensor parallelism |
| [Context parallelism](./08-context-parallelism/intro.md) | the sequence, through the whole model | keys and values, in every attention layer | one sample is too long for one GPU |
| [Pipeline parallelism](./09-pipeline-parallelism/intro.md) | the layers, by depth | one activation tensor between neighbouring stages, and its gradient | the model does not fit and the network between the GPUs is slow |
| [Expert parallelism](./10-expert-parallelism/intro.md) | the experts of a mixture-of-experts layer | tokens, to their experts and back | the model is a mixture of experts |

DDP and FSDP split the **data**: every GPU still computes whole layers, on its own samples. The others split the **model** or the **sequence**: the GPUs work on the same samples together. The methods are not exclusive. Large runs combine several, each along its own dim of a [DeviceMesh](./02-device-mesh-and-dtensor.md#devicemesh).

## Setup used by the snippets

A distributed program is **the same script started N times**, once per GPU. Each copy is a separate process with its own number, its **rank**. `torchrun` starts the copies and tells each one its rank:

```sh
torchrun --nproc-per-node=4 script.py
```

Every snippet in this section is the middle of such a script: it goes in the `work` part of `distributed_main` below, where `rank`, `world_size`, `local_rank` and `device` are already defined.

```python
import os

import torch
import torch.distributed as dist


def show(device, rank, world_size, local_rank, *args):
    message = " ".join(map(str, args))
    # one string, one write: otherwise the lines of different ranks get mixed up mid-line
    print(
        f"[{device}: rank {rank}/{world_size} | local_rank {local_rank}] {message}\n",
        end="",
        flush=True,
    )


def distributed_main(use_cuda: bool = True):
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    # "nccl" -> gpu; "gloo" -> cpu
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")

    # -------------------- setup --------------------
    rank = dist.get_rank()              # this process: 0 .. world_size - 1
    world_size = dist.get_world_size()  # number of processes
    local_rank = int(os.environ["LOCAL_RANK"])

    if use_cuda:
        torch.cuda.set_device(local_rank)  # one GPU per process
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    # -------------------- work --------------------
    show(device, rank, world_size, local_rank)

    # -------------------- teardown --------------------
    dist.barrier()                # wait until every rank got here
    dist.destroy_process_group()


if __name__ == "__main__":
    distributed_main(use_cuda=False)
```

With `use_cuda=False` (`gloo`, CPU), sorted by rank:

```text
[cpu: rank 0/4 | local_rank 0]
[cpu: rank 1/4 | local_rank 1]
[cpu: rank 2/4 | local_rank 2]
[cpu: rank 3/4 | local_rank 3]
```

With `use_cuda=True` (`nccl`, 4 GPUs):

```text
[cuda:0: rank 0/4 | local_rank 0]
[cuda:1: rank 1/4 | local_rank 1]
[cuda:2: rank 2/4 | local_rank 2]
[cuda:3: rank 3/4 | local_rank 3]
```

- **`init_process_group`** connects the processes to each other. Nothing in `torch.distributed` works before it.
- **Backend.** `nccl` is the one for GPUs. `gloo` works on CPU, so every snippet also runs on a laptop without a GPU.
- **`show`** prefixes the device and the rank. The lines of different ranks arrive in any order, and mixed into each other when a line is printed in several writes, so `show` builds one string and writes it once.

> [!NOTE]
> Every output in this section is from a real run with 4 processes, sorted by rank to make it readable. The two basics pages ran on CPU (`gloo`). The topic pages say at the top where their outputs came from, mostly 4 Tesla T4 GPUs (`nccl`). All with torch 2.15.

Longer examples, such as a whole training script, are shown as **complete scripts** instead. They carry their own setup and run as they are.

The environment variables `torchrun` sets for each process:

| Variable | Meaning |
|---|---|
| `RANK` | this process's number across all machines: `0 .. WORLD_SIZE - 1` |
| `LOCAL_RANK` | its number on this machine: use it to pick the GPU |
| `WORLD_SIZE` | total number of processes |
