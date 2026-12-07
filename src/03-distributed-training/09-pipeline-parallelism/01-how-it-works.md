# How It Works

Pipeline parallelism (PP) cuts the model **by depth**. Rank 0 holds the first layers, rank 1 the next ones, and so on. Each piece is a **stage**. Data goes through the stages one after another, like through one model, only that every hop between two stages is a hop between two GPUs.

Outputs on this page: 4x Tesla T4 (`nccl`), torch 2.15. The snippets also run on 4 CPU processes (`gloo`).

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro: `rank`, `world_size`, `device`, `show`.

---

## The idea

<img src="images/pp_stages.svg" alt="A model cut into four stages in a row, one per rank: stage 0 on rank 0 holds blocks 0 and 1, stage 1 on rank 1 holds blocks 2 and 3, stage 2 on rank 2 holds blocks 4 and 5, stage 3 on rank 3 holds blocks 6 and 7. The batch enters stage 0. Solid arrows carry activations from each stage to the next and into the loss, which needs the target. Dashed arrows carry gradients back from the loss through stage 3, 2, 1 to stage 0. Every stage has its own optimizer." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

- **Each rank holds only its own layers.** With 4 ranks, each has about a quarter of the weights, a quarter of the gradients and a quarter of the optimizer state.
- **Forward:** rank 0 runs its layers and sends the result to rank 1. Rank 1 continues from there, and so on. The last rank computes the loss.
- **Backward:** the last rank runs backward through its layers and sends the gradient of what it received back to the rank before it. That rank continues the backward pass, and so on down to rank 0.
- **Update:** every rank now has gradients for its own weights and steps its own optimizer. No weights and no weight gradients ever travel.

How it differs from the data-parallel methods:

| | [DDP](../03-ddp/intro.md) | [FSDP](../05-fsdp2/intro.md) | Pipeline parallelism |
|---|---|---|---|
| What is split | the batch | the batch and the weights | the layers |
| Each rank computes | the whole model on its share of the batch | the whole model on its share of the batch | its own layers on the whole batch |
| Each rank stores | all weights | a shard of every weight | all weights of its own layers |
| What travels | all gradients, every step | all weights and all gradients, every step | one activation tensor per microbatch and hop, and its gradient |

The last row is why PP exists. An activation at a cut is `batch x hidden` numbers (times the sequence length for a transformer). That is tiny next to the weights. The PyTorch docs name the cases where this pays off: very large models, clusters with slow links between machines, and large-model inference.

---

## From scratch: two stages

The whole mechanism is three ideas: send the activation, treat it as a new input on the other side, send its gradient back. Two processes, with plain [`send` and `recv`](../01-communication-primitives.md#point-to-point):

```python
import copy
from torch import nn

torch.manual_seed(0)  # same seed on both ranks: both build the same model and the same data
full = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).to(device)
x = torch.randn(6, 8, device=device)
y = torch.randn(6, 4, device=device)
loss_fn = nn.MSELoss()

# what one process would compute, for comparison
ref = copy.deepcopy(full)
ref_loss = loss_fn(ref(x), y)
ref_loss.backward()

if rank == 0:                                   # stage 0: the first Linear + ReLU
    stage = full[:2]
    h = stage(x)                                # forward
    dist.send(h.detach(), dst=1)                # the activation crosses to rank 1 (no graph goes with it)

    grad_h = torch.empty_like(h)
    dist.recv(grad_h, src=1)                    # wait for dL/dh to come back
    h.backward(grad_h)                          # continue the backward pass from the cut

    diff = (stage[0].weight.grad - ref[0].weight.grad).abs().max().item()
    show(f"stage 0 | got dL/dh {tuple(grad_h.shape)} | max diff of my weight grad vs one process: {diff:.1e}")
else:                                           # stage 1: the last Linear, and the loss
    stage = full[2:]
    h = torch.empty(6, 16, device=device)
    dist.recv(h, src=0)                         # a plain tensor: a new leaf of this rank's graph
    h.requires_grad_()

    loss = loss_fn(stage(h), y)
    loss.backward()                             # fills the stage's weight grads and h.grad
    dist.send(h.grad, dst=0)                    # the gradient crosses back to rank 0

    diff = (stage[0].weight.grad - ref[2].weight.grad).abs().max().item()
    show(f"stage 1 | loss {loss.item():.4f} (one process: {ref_loss.item():.4f}) | max diff of my weight grad: {diff:.1e}")
# [rank 0] stage 0 | got dL/dh (6, 16) | max diff of my weight grad vs one process: 0.0e+00
# [rank 1] stage 1 | loss 0.9043 (one process: 0.9043) | max diff of my weight grad: 0.0e+00
```

Run this one with 2 processes: `torchrun --nproc-per-node=2 script.py`.

- **`h.detach()`**: only the numbers are sent. An autograd graph cannot cross a process boundary, so each rank has its own graph of its own layers.
- **`h.requires_grad_()` on rank 1**: the received tensor becomes a leaf. After `loss.backward()` its `.grad` is \\( \partial L / \partial h \\), the gradient of the loss with respect to the activation at the cut.
- **`h.backward(grad_h)` on rank 0**: backward normally starts from a scalar loss with the seed 1. Here it starts in the middle, from `h`, with the gradient that arrived over the network as the seed.

This is the chain rule from the [backward pass notes](../../01-concepts/03-hooks.md#backward-pass): each layer needs the gradient of its output from the layer after it. Between two stages that "upstream gradient" is simply sent by another process. The weight gradients come out exactly as in one process.

> [!NOTE]
> After rank 0 has sent `h`, it only needs the **graph** behind `h` for the backward pass, not the values in `h`. Megatron-LM uses this to free the output tensor early. That trick, and why it needs a direct call into the autograd engine, is in [Core Autograd](../../01-concepts/04-core-autograd.md#directly-call-c-autograd-engine).

---

## The problem: one rank works, the others wait

Push **one batch** through 4 stages. Rank 1 cannot start before rank 0 has finished. Rank 2 waits for rank 1. At any moment exactly one rank is busy, so 4 GPUs give the speed of one.

The fix is to cut the batch into **microbatches** and send them in one after another. As soon as rank 0 has passed microbatch 0 on, it starts microbatch 1, while rank 1 works on microbatch 0. Now several ranks work at the same time, each on a different microbatch.

<img src="images/pp_microbatches.svg" alt="Three timelines of a forward pass on 4 ranks. With M = 1 microbatch, the ranks work one after another: 4 time steps, each rank works 1, idle 75 percent. With M = 4, each rank starts one step after the rank before it and then works on microbatches 0 to 3 without a pause: 7 time steps, each rank works 4, idle 43 percent. With M = 16, the same staircase with 16 cells per rank: 19 time steps, each rank works 16, idle 16 percent." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

The waiting does not go away completely. Rank 3 still has nothing to do until the first microbatch has passed three other ranks, and rank 0 has nothing to do at the end. This idle time is called the **bubble**.

With \\( P \\) stages and \\( M \\) microbatches, the step takes \\( M + P - 1 \\) time steps and each rank works in \\( M \\) of them:

\\[ \text{idle fraction} = \frac{P - 1}{M + P - 1} \\]

Measured, with a pipeline that only waits and passes a token on:

```python
import time

t = 0.2                                          # pretend every stage needs 0.2 s per microbatch
token = torch.zeros(1, device=device)


def run_pipeline(M):
    """Forward only: M microbatches go through all the ranks. Returns the seconds the whole step took."""
    dist.barrier()
    start = time.perf_counter()
    for m in range(M):
        if rank > 0:
            dist.recv(token, src=rank - 1)       # wait for the stage before me
            token.item()                         # on a GPU recv returns early: reading the value really waits
        time.sleep(t)                            # "compute" this microbatch
        if rank < world_size - 1:
            dist.send(token, dst=rank + 1)       # hand it to the stage after me
    dist.barrier()                               # the step is over when the last stage is done
    return time.perf_counter() - start


run_pipeline(1)                                  # warm-up: the first exchange sets up the connections
for M in (1, 4, 16):
    total = run_pipeline(M)
    if rank == 0:
        busy = M * t
        show(f"M={M:2d}: step took {total:.2f}s, each rank worked {busy:.1f}s, idle {1 - busy / total:.0%}"
             f" | formula (P-1)/(M+P-1) = {(world_size - 1) / (M + world_size - 1):.0%}")
# [rank 0] M= 1: step took 0.80s, each rank worked 0.2s, idle 75% | formula (P-1)/(M+P-1) = 75%
# [rank 0] M= 4: step took 1.41s, each rank worked 0.8s, idle 43% | formula (P-1)/(M+P-1) = 43%
# [rank 0] M=16: step took 3.82s, each rank worked 3.2s, idle 16% | formula (P-1)/(M+P-1) = 16%
```

- **More microbatches, smaller bubble.** The bubble is always \\( P - 1 \\) time steps. More microbatches make each time step shorter, because a microbatch is smaller.
- **More stages, bigger bubble.** With 16 stages and 16 microbatches, almost half of the time is idle (15 / 31).

---

## A full training step

Training also needs the backward pass, and it flows the other way: the last rank starts, rank 0 finishes. So there is a bubble at both ends and in the middle.

<img src="images/pp_timeline_gpipe_small.svg" alt="Timeline of one training step on 4 ranks with 4 microbatches. Each rank first runs the forward of microbatches 0 to 3, starting one time unit after the rank before it. Then the backwards run in the opposite order of ranks: rank 3 starts its backwards right after its last forward, rank 2 two units later, and so on, with rank 0 last. The step is done at time 21. Grey gaps show where ranks are idle: rank 0 waits in the middle, rank 3 at the start and at the end." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram, drawn from the order of operations of `ScheduleGPipe` in torch 2.15. A forward is assumed to take 1 unit of time, a backward 2, communication none.*

- Rank 3 finishes its forwards last and can start its backwards at once. Rank 0 finished its forwards first and waits the longest for the first gradient to come back.
- The idle fraction is the same formula as before: here \\( 3 / 7 = 43\\% \\).

The order in which a rank runs the forwards and backwards of the microbatches is the **schedule**. The one above ("all forwards, then all backwards") is the simplest. Others shrink the bubble or the memory. They are on the [Schedules](./03-schedules.md) page.

### The gradients are the same as in one process

Nothing is approximated. A pipeline step is [gradient accumulation](../../02-training-techniques/05-gradient-accumulation.md) over the microbatches:

- each microbatch gives a gradient, and they add up in `.grad`,
- the sum is divided by \\( M \\) at the end,
- and for a loss that is a mean over samples, the average of the microbatch gradients is the gradient of the whole batch (when all microbatches have the same size).

The [Usage](./02-usage.md) page checks this against a single process for every schedule.

---

## What a rank keeps in memory

| | How much |
|---|---|
| Weights, gradients, optimizer state | only of its own stage: about \\( 1 / P \\) of the model |
| Activations | of every microbatch that went forward through this stage and has not come back yet |
| Buffers | for the activations and gradients it receives from its neighbours |

The second row is the one that depends on the schedule. With "all forwards, then all backwards", a rank holds the activations of **all** \\( M \\) microbatches at the peak, which is as much as running its layers on the whole batch at once. Schedules that start the backward passes early hold fewer.

> [!NOTE]
> PP does not reduce activation memory by itself. It spreads the **layers**, and with them the weights and the activations of those layers, over the ranks. For less activation memory per rank, pick a schedule that keeps fewer microbatches alive, or add [activation checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md) inside a stage.

---

## What it costs

- **The bubble.** Part of every step is idle time, by construction.
- **A sequential chain.** The step is as fast as the slowest stage. Stages have to be balanced by hand.
- **Fixed shapes.** The ranks agree in advance on the shape of everything that crosses a cut. Every batch must have the same size.
- **More moving parts.** One optimizer per rank, data on the first rank, targets on the last, checkpoints in pieces.

What you get for it: a model \\( P \\) times too large for one GPU can train, and the only thing on the network is one small tensor per hop.
