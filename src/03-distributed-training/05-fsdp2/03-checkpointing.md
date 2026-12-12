# Checkpointing

With FSDP no rank has the whole model, so `model.state_dict()` on one rank is only that rank's pieces. `torch.distributed.checkpoint` (DCP) saves and loads such state: every rank writes its own shards, in parallel, and loading works on any number of ranks.

```python
import torch.distributed.checkpoint as dcp

dcp.save(state, checkpoint_id="checkpoint/step_5")  # called on every rank
dcp.load(state, checkpoint_id="checkpoint/step_5")
```

Uses the [setup](./02-usage.md#setup-for-these-pages) from the usage page. Outputs: 4x Tesla T4 (`nccl`), torch 2.15. Everything on this page also runs on 4 CPU processes with `gloo`.

---

## What there is to save

Everything that is sharded in memory is sharded in the state dicts too:

| | What `state_dict()` holds |
|---|---|
| `model.state_dict()` | every value is a `DTensor` with this rank's shard |
| `optimizer.state_dict()` | the AdamW moments are `DTensor` shards as well |

`torch.save(model.state_dict(), path)` on rank 0 would therefore write a quarter of the model. There are two correct ways to save:

| Way | File | Memory needed | Use it for |
|---|---|---|---|
| [DCP](#save-and-load-with-dcp) | a folder, one file per rank | nothing extra: each rank writes what it has | training checkpoints, resuming |
| [one full state dict](#one-normal-file) | a single normal `.pt` file | the full tensors, one at a time, on every rank | the final weights, to load without FSDP |

---

## Setup for this page

An object that knows how to produce and restore the state of the model and the optimizer together, a tiny training function, and a number to tell two models apart.

```python
import os

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful


class AppState(Stateful):
    """Everything to save, as one object. DCP calls state_dict() to save and load_state_dict() to load."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def state_dict(self):
        model_state, optim_state = get_state_dict(self.model, self.optimizer)
        return {"model": model_state, "optim": optim_state}

    def load_state_dict(self, state):
        set_state_dict(self.model, self.optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])


def train(model, optimizer, steps):
    """Train on the given step numbers and return the last loss."""
    for step in steps:
        x, y = make_batch(step)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    return loss.item()


def fingerprint(model):
    """One number that depends on every weight: the output for a fixed input."""
    with torch.no_grad():
        return round(model(torch.ones(1, 20, device=device)).sum().item(), 5)
```

- **`Stateful`** is DCP's protocol: any object with `state_dict()` and `load_state_dict()`. When such an object is a value in the dict given to `dcp.save` or `dcp.load`, DCP calls the method for you.
- **`get_state_dict` / `set_state_dict`** return and restore the model and optimizer state in a form that does not depend on how the model is sharded. The optimizer state is keyed by parameter **name** (`blocks.0.fc1.weight`), not by position. [Why that matters](#why-not-just-the-two-state-dicts).

---

## Save and load with DCP

Train 5 steps and save:

```python
model = sharded_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
train(model, optimizer, range(5))

dcp.save({"app": AppState(model, optimizer)}, checkpoint_id="checkpoint/step_5")  # every rank calls it

if rank == 0:
    show("files:", sorted(os.listdir("checkpoint/step_5")))
    show("fingerprint:", fingerprint(model), "| loss of the next step (step 5):", round(train(model, optimizer, [5]), 6))
else:
    fingerprint(model), train(model, optimizer, [5])  # forward and backward are collectives: every rank runs them
# [rank 0] files: ['.metadata', '__0_0.distcp', '__1_0.distcp', '__2_0.distcp', '__3_0.distcp']
# [rank 0] fingerprint: -0.5991 | loss of the next step (step 5): 0.902325
```

- **`dcp.save` is called on every rank.** Each rank writes its shards to its own file, `__<rank>_0.distcp`. `.metadata` records which piece of which tensor is where.
- **`checkpoint_id` is a folder.** Use a new one for every save, for example one per step.

Load it in a new run, into a model with different weights and a fresh optimizer:

```python
model = sharded_net(seed=123)  # different weights, to see that they get replaced
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

dcp.load({"app": AppState(model, optimizer)}, checkpoint_id="checkpoint/step_5")

if rank == 0:
    show("fingerprint:", fingerprint(model), "| loss of the next step (step 5):", round(train(model, optimizer, [5]), 6))
else:
    fingerprint(model), train(model, optimizer, [5])
# [rank 0] fingerprint: -0.5991 | loss of the next step (step 5): 0.902325
```

The fingerprint matches, so the weights are back. The loss of the next step matches too, and that only happens when the optimizer state was restored as well.

`dcp.load` needs the objects to exist first: you build the model and the optimizer as usual, and it fills them in. It does not create them.

---

## Loading on a different number of ranks

The checkpoint above was written by 4 ranks. The same call loads it with 2:

<img src="images/fsdp2_dcp_checkpoint_files.svg" alt="Left: four ranks, each holding 64 rows of a weight, each write one file into the checkpoint folder, next to a metadata file. Right: two ranks load the checkpoint. Rank 0 reads the files written by ranks 0 and 1 and gets rows 0 to 127. Rank 1 reads the other two files and gets rows 128 to 255." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
model = sharded_net(seed=123)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

dcp.load({"app": AppState(model, optimizer)}, checkpoint_id="checkpoint/step_5")  # saved by 4 ranks

show("ranks:", world_size, "| my shard of fc1.weight:", tuple(model.blocks[0].fc1.weight.to_local().shape),
     "| fingerprint:", fingerprint(model))
# [rank 0] ranks: 2 | my shard of fc1.weight: (128, 64) | fingerprint: -0.5991
# [rank 1] ranks: 2 | my shard of fc1.weight: (128, 64) | fingerprint: -0.5991
```

Each rank now holds half of `fc1.weight` instead of a quarter, and the model is the same. DCP reads the pieces it needs from the four files and cuts them the way the new run wants. A checkpoint is not tied to the number of GPUs that wrote it.

---

## Why not just the two state dicts

Passing `model.state_dict()` and `optimizer.state_dict()` directly looks simpler, and it saves fine. Loading silently loses the optimizer:

```python
model = sharded_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
train(model, optimizer, range(5))
dcp.save({"model": model.state_dict(), "optim": optimizer.state_dict()}, checkpoint_id="checkpoint/naive")

new_model = sharded_net(seed=123)
new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3)  # fresh: it has no state yet
state = {"model": new_model.state_dict(), "optim": new_optimizer.state_dict()}
dcp.load(state, checkpoint_id="checkpoint/naive")  # fills only the entries that `state` already has
new_model.load_state_dict(state["model"])
new_optimizer.load_state_dict(state["optim"])

if rank == 0:
    show("weights restored:", fingerprint(new_model) == fingerprint(model),
         "| optimizer entries saved:", len(optimizer.state_dict()["state"]),
         "| restored:", len(new_optimizer.state_dict()["state"]))
else:
    fingerprint(new_model), fingerprint(model)
# [rank 0] weights restored: True | optimizer entries saved: 28 | restored: 0
```

`dcp.load` fills the entries that the given `state` already has. A fresh optimizer has not taken a step yet, so its state is empty and there is nothing to fill. No error is raised, and training resumes with zeroed AdamW moments.

`get_state_dict` in `AppState` avoids this: it first initializes the optimizer's state, so every entry exists before loading.

> [!WARNING]
> Check a resumed run by comparing the loss of the first step after loading with what the original run gave for that step, as above. Comparing only the weights does not catch a lost optimizer state.

---

## One normal file

To hand the weights to code that knows nothing about FSDP, you need one ordinary `torch.save` file. Two ways: convert a DCP checkpoint that is already on disk, or gather the weights of the model in memory.

### From a DCP checkpoint: the converter

PyTorch ships a converter. From the shell, with the [checkpoint saved above](#save-and-load-with-dcp):

```sh
python -m torch.distributed.checkpoint.format_utils dcp_to_torch checkpoint/step_5 model_full.pt
```

```text
Converting checkpoint from checkpoint/step_5 to model_full.pt using method: 'dcp_to_torch'
```

The same from Python:

```python
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

dcp_to_torch_save("checkpoint/step_5", "model_full.pt")
```

The file has the same nesting as the dict that was given to `dcp.save`, here `{"app": AppState(...)}`. It loads into a plain model:

```python
state = torch.load("model_full.pt")
# {"app": {"model": {"embed.weight": tensor, ...}, "optim": {"state": {...}, "param_groups": [...]}}}

plain = Net()
plain.load_state_dict(state["app"]["model"])  # <All keys matched successfully>
```

- **Run it in one process**: a normal `python`, no `torchrun`, no GPU. It reads the checkpoint folder and needs enough CPU memory for the whole checkpoint. The docstring warns to run it on a single rank only.
- **Every tensor in the file is a full, normal tensor.** The plain model above gave the same fingerprint as the sharded one that was saved: -0.5991.
- **The optimizer state is converted too**, under `state["app"]["optim"]`, keyed by parameter name.
- **The other direction** is `torch_to_dcp` (in Python: `torch_save_to_dcp(file, folder)`): it turns a `torch.save` file into a DCP checkpoint that `dcp.load` can read on any number of ranks. Not run here.

Ran on one CPU process, torch 2.15.

### From the model in memory

Without a checkpoint on disk, build the state dict by hand. [`full_tensor()`](../02-device-mesh-and-dtensor.md#creating-one-distribute_tensor) gathers one tensor.

```python
from torch.distributed.tensor import distribute_tensor

model = sharded_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
train(model, optimizer, range(5))

# 1. FSDP -> one normal file. full_tensor() is a collective: every rank calls it, only rank 0 keeps the result
full = {}
for name, tensor in model.state_dict().items():
    whole = tensor.full_tensor()
    if rank == 0:
        full[name] = whole.cpu()
if rank == 0:
    torch.save(full, "model_full.pt")
dist.barrier()  # the file exists before anyone reads it

# 2. the file loads into a normal, non-distributed model
torch.manual_seed(1)
plain = Net().to(device)
plain.load_state_dict(torch.load("model_full.pt", map_location=device))

# 3. normal file -> FSDP: cut every tensor the way the sharded model wants it
new_model = sharded_net(seed=123)
wanted = new_model.state_dict()
loaded = torch.load("model_full.pt", map_location=device)
sharded = {name: distribute_tensor(tensor, mesh, wanted[name].placements) for name, tensor in loaded.items()}
new_model.load_state_dict(sharded, assign=True)

a, b, c = fingerprint(model), fingerprint(plain), fingerprint(new_model)
if rank == 0:
    show("fingerprints | sharded model:", a, "| plain model from the file:", b, "| sharded model from the file:", c)
# [rank 0] fingerprints | sharded model: -0.5991 | plain model from the file: -0.5991 | sharded model from the file: -0.5991
```

- **Part 1.** `full_tensor()` is a collective, so the loop runs on every rank. Only rank 0 keeps the results, moved to CPU, so the GPUs hold one full tensor at a time.
- **Part 2.** The file is an ordinary state dict.
- **Part 3**, the other direction: [`distribute_tensor`](../02-device-mesh-and-dtensor.md#creating-one-distribute_tensor) cuts each tensor with the placements of the matching parameter. `assign=True` makes the model use these tensors instead of copying into the old ones.

Rank 0 needs enough CPU memory for the whole model. For the optimizer state, use DCP.

---

## Gotchas

- **`torch.save(model.state_dict())` saves shards.** It does not fail. The file holds `DTensor`s with one rank's pieces.
- **A fresh optimizer loads nothing** unless its state exists first. Use `get_state_dict` / `set_state_dict`. See [above](#why-not-just-the-two-state-dicts).
- **Every rank must call `dcp.save` and `dcp.load`.** They are collectives, like `full_tensor()`.
- **Saving into a folder that already holds a checkpoint** overwrites it and prints a warning. Use a new folder per save.
- **The keys must match.** What was saved as `{"app": ...}` must be loaded as `{"app": ...}`. The names inside come from the model's parameter names.
- **All ranks need to see the same folder.** On several machines that means a shared file system.
- **A full state dict needs the full model in one place.** Fine for the final export, a bad idea every few hundred steps on a model that only fits because of FSDP.

Not covered here, both from the DCP docs and not run for these notes: `dcp.async_save` writes in the background so training does not wait, and `FsspecWriter` / `FsspecReader` save to cloud storage.

Next: [Tuning & Gotchas](./04-tuning-and-gotchas.md).
