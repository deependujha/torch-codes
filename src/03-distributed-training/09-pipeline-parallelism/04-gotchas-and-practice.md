# Gotchas & Practice

What breaks a pipeline, and the things a real training script needs on top of `schedule.step`: gradient clipping, checkpoints, data parallelism.

Outputs on this page: 4x Tesla T4 (`nccl`), torch 2.15. The snippets use the [topic setup](./02-usage.md#setup-for-the-snippets).

---

## Rules that break a pipeline

### The shapes are fixed after the first step

A stage sizes its receive buffers from the first microbatch it sees. Every later microbatch must have the same shape. So:

- **every batch has the same size**: `drop_last=True` on the loader,
- **the batch size is a multiple of `n_microbatches`**: 30 rows in 4 microbatches are cut 8, 8, 7, 7,
- **validation uses the training batch size**.

Break it and the failure is ugly. Seen on 4 CPU processes, after a first step with batches of 32, then one batch of 30:

```text
[rank 3] RuntimeError: The size of tensor a (8) must match the size of tensor b (7) at non-singleton dimension 0
[rank 0] [rank 1] [rank 2]   ... wait forever
```

The error comes out of the loss function on the last rank, where an output of the old size meets a target of the new size. It does not mention pipelining. And the other ranks hang, waiting for a neighbour that has stopped.

### Every rank calls `step`, every iteration

`step` is a collective, like [`all_reduce`](../01-communication-primitives.md#gotchas). A rank that skips it, or catches an exception and moves on, leaves its neighbours blocked in a receive. When a pipeline hangs, look for the rank that raised first.

### The first and the last rank must see the same batch

Inputs enter on the first stage, targets on the last. If the two ranks shuffle their data differently, the loss compares outputs with the targets of other samples. Nothing raises: the model just does not learn. Give every rank the same seeds for the sampler, as the [training script](./02-usage.md#a-complete-training-script) does.

### `scale_grads` must match the loss

The gradients of the microbatches are **added** in `.grad`. What that sum means depends on the loss:

```python
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe


def grad_norm(loss_fn, scale_grads):
    blocks = make_blocks(4)
    stage = PipelineStage(blocks[rank], rank, world_size, device)
    schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn, scale_grads=scale_grads)
    schedule.step(x, target=y, losses=[])
    return blocks[rank][0].weight.grad.norm().item()


mean_scaled = grad_norm(nn.MSELoss(), scale_grads=True)                   # the default
mean_unscaled = grad_norm(nn.MSELoss(), scale_grads=False)
sum_unscaled = grad_norm(nn.MSELoss(reduction="sum"), scale_grads=False)

# one process, whole batch
full = nn.Sequential(*make_blocks(4))
nn.MSELoss()(full(x), y).backward()
ref_mean = full[rank][0].weight.grad.norm().item()
full.zero_grad()
nn.MSELoss(reduction="sum")(full(x), y).backward()
ref_sum = full[rank][0].weight.grad.norm().item()

show(f"mean loss: scaled {mean_scaled:.4f} (one process {ref_mean:.4f}) | not scaled {mean_unscaled:.4f} = {mean_unscaled / ref_mean:.1f}x too big"
     f" | sum loss, not scaled {sum_unscaled:.2f} (one process {ref_sum:.2f})")
# [rank 0] mean loss: scaled 0.0505 (one process 0.0505) | not scaled 0.2021 = 4.0x too big | sum loss, not scaled 103.47 (one process 103.47)
# [rank 1] mean loss: scaled 0.0498 (one process 0.0498) | not scaled 0.1993 = 4.0x too big | sum loss, not scaled 102.06 (one process 102.06)
# [rank 2] mean loss: scaled 0.0501 (one process 0.0501) | not scaled 0.2002 = 4.0x too big | sum loss, not scaled 102.50 (one process 102.50)
# [rank 3] mean loss: scaled 0.0565 (one process 0.0565) | not scaled 0.2258 = 4.0x too big | sum loss, not scaled 115.62 (one process 115.62)
```

| `loss_fn` reduces by | `scale_grads` | Result |
|---|---|---|
| mean (the default of most losses) | `True` (default) | the gradient of the mean over the whole batch. Correct |
| mean | `False` | `n_microbatches` times too large |
| sum | `False` | the gradient of the sum over the whole batch. Correct |
| sum | `True` | `n_microbatches` times too small |

### The rest

- **`losses` and the output exist only on the rank that owns the last stage.** That is the last rank, or rank 0 for the [V placement](./03-schedules.md#several-stages-per-rank).
- **`step` raises under `torch.no_grad()`.** Use [`eval`](./02-usage.md#evaluation-and-inference).
- **`eval` with a `loss_fn` needs `target`** on the rank with the last stage.
- **Each schedule has its own rule for `n_microbatches`.** See [Schedules](./03-schedules.md#gotchas).
- **Pass `return_outputs=False` to `step` in training.** By default the last stage keeps the output of every microbatch to hand you the joined result. In the [memory test](./03-schedules.md#measured-on-4-t4s) that was 60 MB more on the last rank under 1F1B (640 MB against 580 MB).
- **Runs with Adam do not match a single process bit for bit.** See the note in [Usage](./02-usage.md#a-complete-training-script).

---

## Gradient clipping

`clip_grad_norm_` needs the norm of the gradient of the **whole model**. A rank only has its own piece, so clipping per rank would use four different, smaller norms. Add up the squares over the ranks first:

```python
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

blocks = make_blocks(4)
stage = PipelineStage(blocks[rank], rank, world_size, device)
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)
schedule.step(x, target=y, losses=[])

# the norm of the whole model's gradient: every rank adds the squares of its own piece
my_squares = sum(p.grad.pow(2).sum() for p in blocks[rank].parameters())
all_squares = my_squares.clone()
dist.all_reduce(all_squares)
global_norm = all_squares.sqrt().item()

max_norm = 0.1
scale = min(1.0, max_norm / (global_norm + 1e-6))           # the same factor on every rank
for p in blocks[rank].parameters():
    p.grad.mul_(scale)

full = nn.Sequential(*make_blocks(4))                       # one process, for comparison
loss_fn(full(x), y).backward()
ref_norm = torch.nn.utils.clip_grad_norm_(full.parameters(), max_norm).item()
show(f"norm of my piece {my_squares.sqrt().item():.4f} | global norm {global_norm:.4f} (one process {ref_norm:.4f}) | scale {scale:.3f}")
# [rank 0] norm of my piece 0.0510 | global norm 0.1171 (one process 0.1171) | scale 0.854
# [rank 1] norm of my piece 0.0520 | global norm 0.1171 (one process 0.1171) | scale 0.854
# [rank 2] norm of my piece 0.0562 | global norm 0.1171 (one process 0.1171) | scale 0.854
# [rank 3] norm of my piece 0.0725 | global norm 0.1171 (one process 0.1171) | scale 0.854
```

- One [`all_reduce`](../01-communication-primitives.md#all_reduce) of one number per step.
- Every rank scales its gradients by the same factor, as one process would.

The same goes for anything else that looks at the whole model at once: a logged gradient norm, a parameter count, a weight norm.

---

## One optimizer and one LR schedule per rank

- Each rank creates its optimizer over its own stage's parameters, with the same hyperparameters as the others.
- Each rank creates and steps its own LR scheduler. They stay in step because every rank does the same number of steps.
- Optimizer state (momentum, Adam moments) lives with the stage. Save it with the stage.

---

## Checkpoints

Every rank saves its own piece. If the stage modules keep the parameter names of the full model (the `ModuleDict` pattern, or the tracer), the pieces are disjoint parts of one state dict:

```python
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleDict({str(i): block for i, block in enumerate(make_blocks(4))})

    def forward(self, h):
        for layer in self.layers.values():
            h = layer(h)
        return h


stage_module = Net()
for i in range(4):
    if i != rank:
        del stage_module.layers[str(i)]                    # keep only my layer; its name stays "layers.<rank>"

stage = PipelineStage(stage_module, rank, world_size, device)
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)
optimizer = torch.optim.SGD(stage_module.parameters(), lr=0.1)
schedule.step(x, target=y, losses=[])
optimizer.step()                                           # the weights are now different from the initial ones

torch.save(stage_module.state_dict(), f"stage_{rank}.pt")  # every rank saves its own piece
show("saved", list(stage_module.state_dict().keys()))

with torch.no_grad():
    output = schedule.eval(x, target=y, losses=[])
dist.barrier()                                             # all four files are written

if rank == world_size - 1:
    merged = {}
    for r in range(world_size):
        merged.update(torch.load(f"stage_{r}.pt", map_location=device))
    whole = Net()                                          # one process, the whole model
    whole.load_state_dict(merged)                          # strict: every key must be there
    show("whole model from the 4 files gives the pipeline's output:", torch.allclose(whole(x), output, atol=1e-6))
# [rank 0] saved ['layers.0.0.weight', 'layers.0.0.bias']
# [rank 1] saved ['layers.1.0.weight', 'layers.1.0.bias']
# [rank 2] saved ['layers.2.0.weight', 'layers.2.0.bias']
# [rank 3] saved ['layers.3.0.weight', 'layers.3.0.bias']
# [rank 3] whole model from the 4 files gives the pipeline's output: True
```

- **Merging is a `dict.update`**, and the result loads into the whole model with `strict=True`.
- **To resume**, each rank loads its own file. To resume with another number of stages, merge first and let each new stage pick its keys (`load_state_dict(..., strict=False)` on the stage module).
- Save the optimizer state of each rank the same way.

---

## Balancing the stages

The pipeline moves at the speed of its slowest stage. A stage that takes twice as long as the others makes every other rank wait for it on every microbatch.

- Equal numbers of blocks are not equal work. The first stage also has the embedding, the last one the output layer and the loss.
- Measure the time of a forward and backward per stage, and move blocks until they are close.
- Memory is uneven too: with 1F1B the first ranks hold more microbatches than the last ones (see [Schedules](./03-schedules.md#1f1b)).

> [!TIP]
> When you time things by hand on GPUs, remember that `nccl` calls return before the data has moved. In the [bubble measurement](./01-how-it-works.md#the-problem-one-rank-works-the-others-wait), `dist.recv` alone did not make a rank wait: only reading the received value did. Call `torch.cuda.synchronize()` before you read the clock.

---

## Combining with data parallelism

Pipeline parallelism splits the model. It says nothing about the batch. To also train on more data per step, run **several copies of the pipeline** and average their gradients, with a 2D [mesh](../02-device-mesh-and-dtensor.md#two-dimensions): one dim for the copies, one for the stages.

4 ranks as 2 copies of a 2-stage pipeline, with [DDP](../03-ddp/intro.md) between the copies:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
from torch.nn.parallel import DistributedDataParallel as DDP

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "pp"))   # 2 copies of a 2-stage pipeline
replica, stage_index = mesh.get_coordinate()

blocks = make_blocks(4)
stage_module = nn.Sequential(*blocks[2 * stage_index: 2 * stage_index + 2])        # 2 blocks per stage
stage_module = DDP(stage_module, process_group=mesh.get_group("dp"))               # same stage, other copy: average gradients
stage = PipelineStage(stage_module, stage_index, num_stages=2, device=device, group=mesh.get_group("pp"))
schedule = ScheduleGPipe(stage, n_microbatches=4, loss_fn=loss_fn)

xb, yb = x.chunk(2)[replica], y.chunk(2)[replica]                                  # each copy trains on its half of the batch
schedule.step(xb, target=yb, losses=[])

# one process, the whole model, the whole batch
full = nn.Sequential(*make_blocks(4))
loss_fn(full(x), y).backward()
diff = (stage_module.module[0][0].weight.grad - full[2 * stage_index][0].weight.grad).abs().max().item()
show(f"copy {replica}, stage {stage_index} | max grad diff vs one process on the whole batch: {diff:.0e}")
# [rank 0] copy 0, stage 0 | max grad diff vs one process on the whole batch: 9e-10
# [rank 1] copy 0, stage 1 | max grad diff vs one process on the whole batch: 6e-10
# [rank 2] copy 1, stage 0 | max grad diff vs one process on the whole batch: 9e-10
# [rank 3] copy 1, stage 1 | max grad diff vs one process on the whole batch: 6e-10
```

- **`group=mesh.get_group("pp")`** on the stage: activations and gradients move inside one copy of the pipeline.
- **`process_group=mesh.get_group("dp")`** on DDP: gradients are averaged between the ranks that hold the **same stage** in different copies.
- **Each copy gets its own share of the batch.**
- The result is the gradient of one process on the whole batch.

What happens inside (read in `stage.py`): the stage runs every microbatch under DDP's `no_sync()`, and lets DDP do its gradient `all_reduce` only on the last backward of the step. The pipeline divides by the number of microbatches, DDP by the number of copies.

The same works with [FSDP](../05-fsdp2/intro.md) in place of DDP: wrap the stage module, then build the stage (`build_stage(...)` when it came from the tracer). The multi-stage schedules then also plan when each stage's weights are gathered and freed (`max_active_stages`, `unshard_lookahead`). And a stage can use [tensor parallelism](../06-tensor-parallelism/intro.md) inside. The PyTorch docs point to TorchTitan for an example that combines all three. From the docs, not run here.

---

## When not to use it

- **The model fits on one GPU.** Then DDP uses the extra GPUs with no bubble and far less to get wrong.
- **The network between your GPUs is fast.** PP is for when moving weights is too expensive. On a fast link, FSDP also splits the weights over the GPUs, and the model does not become a chain with a bubble.
- **You cannot cut the batch finely enough.** A small bubble needs many microbatches per step. The team behind [a 1T-parameter training run](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch) considered PP and chose FSDP with expert parallelism. One of their reasons: deep PP "needs many microbatches per step to keep its bubble small", and that makes each step long, which slows down finding problems and tuning at scale.
- **The model has no clean cuts.** Skip connections that jump over many layers, or tensors shared between far-apart layers, all have to cross every cut in between.

When it is the right tool, according to the PyTorch docs: large-scale training, clusters with limited bandwidth, and inference of large models. What these have in common is that the work on one device is too short to hide the communication the other methods need.

---

## Debugging

- **A hang** almost always means one rank stopped or was never in the step. Print with the rank prefix and find the first error.
- **Print the plan**: `schedule.pipeline_order` shows what every rank will do, in order ([Schedules](./03-schedules.md#the-plan-is-data)).
- **Logging**: `TORCH_LOGS=+pp` turns on the package's debug messages (from the docs, not run here).
- **Check against one process** on a small model first, as these pages do: same seed, same batch, compare the loss and one gradient norm per stage.

---

## References

- [`torch.distributed.pipelining` documentation (2.15)](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html)
- [Domyn: training a 1T MoE on EU public infrastructure with PyTorch](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch)
- [Core Autograd](../../01-concepts/04-core-autograd.md#directly-call-c-autograd-engine): the Megatron-LM trick for freeing a stage's output early
