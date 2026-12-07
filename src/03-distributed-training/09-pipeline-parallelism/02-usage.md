# Usage

`torch.distributed.pipelining` does the work described on the [previous page](./01-how-it-works.md): it cuts the batch into microbatches, sends activations and gradients between the ranks, and runs the forwards and backwards in the order of a schedule.

```python
stage = PipelineStage(stage_module, stage_index=rank, num_stages=world_size, device=device)
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)
schedule.step(x, target=y, losses=losses)
```

Outputs on this page: 4x Tesla T4 (`nccl`), torch 2.15. Everything also runs on 4 CPU processes (`gloo`).

> [!NOTE]
> The PyTorch docs call this package alpha: its API may still change. These notes are checked on torch 2.15.

---

## The three objects

| Object | What it is | Who makes it |
|---|---|---|
| stage module | an ordinary `nn.Module` that holds **this rank's layers** | you, or the tracer |
| `PipelineStage` | wraps the stage module. Knows its position in the pipeline, keeps the buffers, sends and receives | one per stage, on the rank that owns it |
| schedule | decides the order of forwards and backwards over the microbatches. Has `step()` and `eval()` | one per rank |

Every rank runs the same script and builds these three for its own stage. Nothing is shared: the ranks only meet through the tensors they send each other.

---

## Setup for the snippets

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro (`rank`, `world_size`, `device`, `show`). The snippets on this page, on [Schedules](./03-schedules.md) and on [Gotchas & Practice](./04-gotchas-and-practice.md) also start with this:

```python
from torch import nn

DIM = 64


def make_blocks(n):
    """n blocks of the same shape. The seed makes every rank build exactly the same weights."""
    torch.manual_seed(0)
    return [nn.Sequential(nn.Linear(DIM, DIM), nn.Tanh()).to(device) for _ in range(n)]


torch.manual_seed(1)
x = torch.randn(32, DIM, device=device)  # one batch of inputs
y = torch.randn(32, DIM, device=device)  # and its targets
loss_fn = nn.MSELoss()
```

- **`make_blocks`** gives the whole model as a list of blocks. Every rank calls it and gets the same weights, keeps the blocks of its own stage, and can also build the whole model to check a result against one process.
- **`x`, `y`** are the same on every rank too. The pipeline only uses `x` on the first stage and `y` on the last.

A few snippets are marked "one process". Run those with plain `python`: they start with `import torch` and `device = "cuda" if torch.cuda.is_available() else "cpu"`, then the block above.

---

## Build a stage by hand

The model is 4 blocks, and there are 4 ranks. Rank `r` takes block `r`.

```python
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

blocks = make_blocks(4)                         # the whole model: 4 blocks
stage_module = blocks[rank]                     # this rank keeps block number `rank`

stage = PipelineStage(stage_module, stage_index=rank, num_stages=world_size, device=device)
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)

losses = []
output = schedule.step(x, target=y, losses=losses)   # the same call on every rank

grad_norm = stage_module[0].weight.grad.norm().item()
show(f"output {None if output is None else tuple(output.shape)} | losses {[round(l.item(), 4) for l in losses]} | my grad norm {grad_norm:.4f}")
# [rank 0] output None | losses [] | my grad norm 0.0505
# [rank 1] output None | losses [] | my grad norm 0.0498
# [rank 2] output None | losses [] | my grad norm 0.0501
# [rank 3] output (32, 64) | losses [1.0497, 0.9353, 1.0328, 0.939] | my grad norm 0.0565
```

- **`PipelineStage(module, stage_index, num_stages, device)`**: which module, where it sits, how long the pipeline is. The shapes of what it sends and receives are found out during the first step.
- **`n_microbatches=4`**: the batch of 32 is cut into 4 microbatches of 8.
- **`schedule.step(...)` is called on every rank**, like a collective. It returns when the forward and backward of all microbatches are done on this rank.
- **Only the first stage uses `x`. Only the last stage uses `target`**, fills `losses` (one loss per microbatch) and gets the output back. On the other ranks `step` returns `None` and `losses` stays empty.
- **After `step`, the gradients are in `.grad`** of the stage module's parameters, summed over the microbatches and divided by their number. The optimizer step is yours to do.

The same model and batch in one process:

```python
full = nn.Sequential(*make_blocks(4))           # one process, the whole model
print("loss per microbatch:", [round(loss_fn(full(xm), ym).item(), 4) for xm, ym in zip(x.chunk(4), y.chunk(4))])

loss = loss_fn(full(x), y)                      # the whole batch at once
loss.backward()
print("loss of the whole batch:", round(loss.item(), 4))
print("grad norm per block:", [round(block[0].weight.grad.norm().item(), 4) for block in full])
# loss per microbatch: [1.0497, 0.9353, 1.0328, 0.939]
# loss of the whole batch: 0.9892
# grad norm per block: [0.0505, 0.0498, 0.0501, 0.0565]
```

The microbatch losses and the gradient norm of every block are the same as in the pipeline.

### `PipelineStage` arguments

| Argument | Meaning |
|---|---|
| `submodule` | the stage module |
| `stage_index`, `num_stages` | position of this stage and length of the pipeline |
| `device` | where this stage runs |
| `input_args`, `output_args` | example input / output tensors. Optional: without them the shapes are taken from the first microbatch |
| `group` | process group used for send and recv. Default: the world. Needed when the pipeline is one dim of a [mesh](../02-device-mesh-and-dtensor.md#devicemesh) |

### Schedule arguments

Every schedule class takes these:

| Argument | Default | Meaning |
|---|---|---|
| `stage` (or `stages`) | | the `PipelineStage` of this rank. A list for the schedules with several stages per rank |
| `n_microbatches` | | how many pieces each batch is cut into |
| `loss_fn` | `None` | called as `loss_fn(output, target)` on the last stage, once per microbatch. Without it there is no backward pass |
| `scale_grads` | `True` | divide the summed gradients by `n_microbatches` at the end of `step` |
| `args_chunk_spec`, `kwargs_chunk_spec` | `None` | how to cut the inputs into microbatches. Default: along dim 0 |
| `output_merge_spec` | `None` | how to join the outputs of the microbatches. Default: concatenate along dim 0 |

### `step` arguments

| Argument | Meaning |
|---|---|
| `*args`, `**kwargs` | the whole-batch inputs of the model. Used on the first stage only |
| `target` | the whole-batch target. Used on the last stage only |
| `losses` | a list you pass in. The last stage fills it with one loss per microbatch |
| `return_outputs` | `True`: the last stage keeps every microbatch output, joins them and returns them. Pass `False` in training when you do not need them |
| `arg_mbs`, `kwarg_mbs`, `target_mbs` | inputs that are **already** cut into microbatches, in place of the three above |

---

## Let the tracer cut the model

Building stage modules by hand means the model must be written so that it can be cut. For a model that is not, `pipeline()` traces it (with `torch.export`) and cuts the traced graph where you say. One process:

```python
from torch.distributed.pipelining import SplitPoint, pipeline


class Net(nn.Module):                                   # an ordinary model, not written with cutting in mind
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(make_blocks(4))
        self.head = nn.Linear(DIM, DIM).to(device)

    def forward(self, h):
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


model = Net()
microbatch = x[:8]                                      # an example input with the size of ONE microbatch

pipe = pipeline(
    module=model,
    mb_args=(microbatch,),
    split_spec={                                        # cut before these submodules -> 4 stages
        "layers.1": SplitPoint.BEGINNING,
        "layers.2": SplitPoint.BEGINNING,
        "layers.3": SplitPoint.BEGINNING,
    },
)
print("stages:", pipe.num_stages)
for i in range(pipe.num_stages):
    print(f"stage {i} owns", [name for name, _ in pipe.get_stage_module(i).named_parameters()])
print("pipe(x) equals model(x):", torch.allclose(pipe(microbatch)[0], model(microbatch)))
print("same Parameter objects as the model:", pipe.get_stage_module(0).get_parameter("layers.0.0.weight") is model.layers[0][0].weight)
# stages: 4
# stage 0 owns ['layers.0.0.weight', 'layers.0.0.bias']
# stage 1 owns ['layers.1.0.weight', 'layers.1.0.bias']
# stage 2 owns ['layers.2.0.weight', 'layers.2.0.bias']
# stage 3 owns ['layers.3.0.weight', 'layers.3.0.bias', 'head.weight', 'head.bias']
# pipe(x) equals model(x): True
# same Parameter objects as the model: True
```

- **`split_spec`** maps a submodule name to `SplitPoint.BEGINNING` (cut before it runs) or `SplitPoint.END` (cut after it). \\( n \\) cuts give \\( n + 1 \\) stages.
- **`mb_args`** is an example input of the size of one microbatch. The tracer needs it to run the model once.
- **Names are kept.** Stage 3 owns `layers.3...` and `head...` under their original names, so checkpoints and anything else that goes by parameter name keeps working.
- **The stages hold the model's own parameters**, not copies.

On 4 ranks, each rank traces the model the same way and builds its own stage from the result:

```python
from torch.distributed.pipelining import ScheduleGPipe, SplitPoint, pipeline


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(make_blocks(4))
        self.head = nn.Linear(DIM, DIM).to(device)

    def forward(self, h):
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


model = Net()                                           # every rank traces the same model the same way
pipe = pipeline(model, mb_args=(x[:8],), split_spec={f"layers.{i}": SplitPoint.BEGINNING for i in (1, 2, 3)})

stage = pipe.build_stage(rank, device)                  # a PipelineStage for stage number `rank`
stage_module = pipe.get_stage_module(rank)              # its nn.Module: give this to the optimizer
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)

losses = []
schedule.step(x, target=y, losses=losses)

reference = Net()                                       # one process, whole batch
ref_loss = loss_fn(reference(x), y)
ref_loss.backward()
ref_grads = dict(reference.named_parameters())
diff = max((p.grad - ref_grads[name].grad).abs().max().item() for name, p in stage_module.named_parameters())
show(f"stage {rank} owns {len(list(stage_module.parameters()))} tensors | max grad diff vs one process {diff:.0e}"
     + (f" | loss {torch.stack(losses).mean().item():.5f} (one process {ref_loss.item():.5f})" if losses else ""))
# [rank 0] stage 0 owns 2 tensors | max grad diff vs one process 6e-10
# [rank 1] stage 1 owns 2 tensors | max grad diff vs one process 6e-10
# [rank 2] stage 2 owns 2 tensors | max grad diff vs one process 7e-10
# [rank 3] stage 3 owns 4 tensors | max grad diff vs one process 2e-09 | loss 0.99122 (one process 0.99122)
```

| Call | Returns |
|---|---|
| `pipe.num_stages` | number of stages |
| `pipe.get_stage_module(i)` | the `nn.Module` of stage `i`: for the optimizer, for checkpoints, for wrapping in DDP or FSDP |
| `pipe.build_stage(i, device, group=None)` | a ready `PipelineStage` for stage `i` |
| `build_stage(module, i, pipe.info(), device, group=None)` | the same, for a stage module you changed first (for example wrapped in DDP) |

Cuts can also be marked inside `forward`. `pipe_split()` does nothing when the model runs normally. One process again:

```python
from torch.distributed.pipelining import pipe_split, pipeline


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = make_blocks(3)

    def forward(self, h):
        h = self.a(h)
        pipe_split()            # cut here
        h = self.b(h)
        pipe_split()            # and here
        return self.c(h)


model = Net()
pipe = pipeline(model, mb_args=(x[:8],))      # no split_spec: the marks in forward decide
print("stages:", pipe.num_stages, [[name for name, _ in pipe.get_stage_module(i).named_parameters()] for i in range(pipe.num_stages)])
print("model(x) still works as before:", tuple(model(x[:8]).shape))
# stages: 3 [['a.0.weight', 'a.0.bias'], ['b.0.weight', 'b.0.bias'], ['c.0.weight', 'c.0.bias']]
# model(x) still works as before: (8, 64)
```

> [!WARNING]
> The tracer only works for models that `torch.export` can capture as one graph (a Python `if` that depends on tensor values is the usual obstacle). And in the snippets above every rank builds the **whole** model before tracing it, which is no use when the model does not fit in one process. For big models, write the model so that it can be cut by hand, as in the next section.

---

## A complete training script

Four stages of two blocks each, trained with the 1F1B schedule and validated through the same pipeline.

```python
"""train_pp.py - pipeline parallelism: one stage of the model per process.

    torchrun --nproc-per-node=4 train_pp.py
"""
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.utils.data import DataLoader, TensorDataset

use_cuda = torch.cuda.is_available()
dist.init_process_group(backend="nccl" if use_cuda else "gloo")
rank, world_size = dist.get_rank(), dist.get_world_size()
if use_cuda:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
device = torch.device("cuda" if use_cuda else "cpu")


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))


class Net(nn.Module):
    """Written to be cut: any part may be missing, and forward skips what is not there."""

    def __init__(self, in_dim=20, dim=64, depth=8, classes=2):
        super().__init__()
        self.embed = nn.Linear(in_dim, dim)
        # a ModuleDict, not a ModuleList: deleting a layer does not rename the ones that stay
        self.layers = nn.ModuleDict({str(i): Block(dim) for i in range(depth)})
        self.head = nn.Linear(dim, classes)

    def forward(self, x):
        h = self.embed(x) if self.embed is not None else x
        for layer in self.layers.values():
            h = layer(h)
        return self.head(h) if self.head is not None else h


def build_stage_module(stage_index, num_stages, depth=8):
    """The whole model, minus everything that belongs to the other stages."""
    torch.manual_seed(0)  # the same initial weights, whichever rank builds it
    model = Net(depth=depth)
    per_stage = depth // num_stages
    mine = range(stage_index * per_stage, (stage_index + 1) * per_stage)
    for i in range(depth):
        if i not in mine:
            del model.layers[str(i)]
    if stage_index != 0:
        model.embed = None
    if stage_index != num_stages - 1:
        model.head = None
    return model


# Data. Every rank builds the same loaders with the same seeds, so all ranks walk through
# the same batches in the same order. The first stage needs the inputs, the last one the targets.
X = torch.randn(1024, 20, generator=torch.Generator().manual_seed(0))
Y = (X.sum(dim=1) > 0).long()
train_loader = DataLoader(TensorDataset(X[:896], Y[:896]), batch_size=64, shuffle=True, drop_last=True,
                          generator=torch.Generator().manual_seed(1))
val_loader = DataLoader(TensorDataset(X[896:], Y[896:]), batch_size=64, drop_last=True)  # same batch size as training

stage_module = build_stage_module(rank, world_size).to(device)
stage = PipelineStage(stage_module, stage_index=rank, num_stages=world_size, device=device)
schedule = Schedule1F1B(stage, n_microbatches=8, loss_fn=nn.CrossEntropyLoss())
optimizer = torch.optim.SGD(stage_module.parameters(), lr=0.02, momentum=0.9)  # one optimizer per rank, for its own stage

is_first, is_last = rank == 0, rank == world_size - 1
names = [name for name, _ in stage_module.named_parameters()]
print(f"[rank {rank}] stage {rank}: {len(names)} tensors, from {names[0]} to {names[-1]}", flush=True)

for epoch in range(3):
    stage_module.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        inputs = (xb.to(device),) if is_first else ()   # only the first stage feeds the batch in
        target = yb.to(device) if is_last else None     # only the last stage computes the loss
        losses = []
        schedule.step(*inputs, target=target, losses=losses)  # forward and backward of all microbatches
        optimizer.step()
        if is_last:
            train_loss += torch.stack(losses).mean().item()

    # validation: forward only, through the same pipeline
    stage_module.eval()
    val_loss, correct = 0.0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            inputs = (xb.to(device),) if is_first else ()
            target = yb.to(device) if is_last else None
            losses = []
            logits = schedule.eval(*inputs, target=target, losses=losses)  # the last stage gets the merged output
            if is_last:
                val_loss += torch.stack(losses).mean().item()
                correct += (logits.argmax(dim=1) == target).sum().item()
    if is_last:
        print(f"[rank {rank}] epoch {epoch}: train loss {train_loss / len(train_loader):.4f} | "
              f"val loss {val_loss / len(val_loader):.4f} | val accuracy {correct / (len(val_loader) * 64):.3f}", flush=True)

dist.barrier()
dist.destroy_process_group()
```

```text
[rank 0] stage 0: 14 tensors, from embed.weight to layers.1.fc2.bias
[rank 1] stage 1: 12 tensors, from layers.2.norm.weight to layers.3.fc2.bias
[rank 2] stage 2: 12 tensors, from layers.4.norm.weight to layers.5.fc2.bias
[rank 3] stage 3: 14 tensors, from layers.6.norm.weight to head.bias
[rank 3] epoch 0: train loss 0.4558 | val loss 0.2646 | val accuracy 0.875
[rank 3] epoch 1: train loss 0.1895 | val loss 0.2429 | val accuracy 0.906
[rank 3] epoch 2: train loss 0.1113 | val loss 0.2204 | val accuracy 0.906
```

What to notice:

- **A model that is easy to cut.** `Net` skips the parts that are `None` and keeps its blocks in a `ModuleDict`. A stage is "the whole model minus what belongs to the others". The parameter names stay the same as in the full model (`layers.2.norm.weight`), which makes checkpoints simple. This is the pattern the PyTorch docs recommend. For a model that does not fit in one process, the docs build it on the `meta` device first (that uses no memory) and delete the other stages' parts there (from the docs, not run here).
- **One optimizer per rank**, over the parameters of its own stage. A learning rate scheduler is per rank too.
- **Data.** Every rank builds the same loaders with the same seeds. Rank 0 only needs the inputs and the last rank only the targets, but they must be looking at the **same batch**. If their loaders shuffle differently, the model trains on inputs paired with the wrong targets and nothing raises.
- **`drop_last=True`, and the same batch size for validation.** The shapes are fixed after the first step.
- **`schedule.eval(...)`** is the forward-only version of `step`. It still computes the loss on the last stage, so the last rank passes `target`.

The same model, data and optimizer in one process, with a plain training loop:

```text
epoch 0: train loss 0.4558 | val loss 0.2646 | val accuracy 0.875
epoch 1: train loss 0.1895 | val loss 0.2429 | val accuracy 0.906
epoch 2: train loss 0.1113 | val loss 0.2204 | val accuracy 0.906
```

The numbers are identical.

> [!NOTE]
> With `AdamW` in place of `SGD` the two runs drift apart in the fourth decimal after a couple of epochs (train loss 0.1064 against 0.1060 in epoch 2, on CPU). That is not a bug. The pipeline adds up the microbatch gradients in another order, so the last bits differ, and Adam's division by the gradient size amplifies tiny differences. With `SGD` that does not happen.

---

## Evaluation and inference

`step` needs gradients. Under `torch.no_grad()` it refuses and points to `eval`:

```python
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

blocks = make_blocks(4)
stage = PipelineStage(blocks[rank], rank, world_size, device)
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)

with torch.no_grad():
    try:
        schedule.step(x, target=y, losses=[])
    except RuntimeError as e:
        if rank == 0:
            show("RuntimeError:", e)
    losses = []
    output = schedule.eval(x, target=y, losses=losses)      # the forward-only call
if rank == world_size - 1:
    show("eval: output", tuple(output.shape), "requires_grad", output.requires_grad, "| losses", [round(l.item(), 4) for l in losses])
# [rank 0] RuntimeError: step() requires gradients to be enabled for backward computation; it should not be used under torch.no_grad() context. Please call eval() instead.
# [rank 3] eval: output (32, 64) requires_grad False | losses [1.0497, 0.9353, 1.0328, 0.939]
```

- `eval` takes the same arguments as `step` and runs only the forwards.
- For pure inference, make the schedule without a `loss_fn`. Then no `target` is needed, and `eval(x)` or `step(x)` returns the output on the last rank (checked on CPU).

---

## Gotchas

The ones that bite first. The full list is on [Gotchas & Practice](./04-gotchas-and-practice.md).

- **Call `step` on every rank**, every time. A rank that skips a step leaves its neighbours waiting forever.
- **`losses` and the output only exist on the rank with the last stage.** Log from there.
- **The optimizer is not part of the schedule.** `zero_grad()` before `step`, `optimizer.step()` after it, on every rank.
- **Same batch on the first and the last rank.** See the data note above.
- **`eval` with a `loss_fn` needs `target` on the last rank.** Without it: `TypeError: 'NoneType' object is not subscriptable`.
