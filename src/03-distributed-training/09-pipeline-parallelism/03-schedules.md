# Schedules

A **schedule** is the order in which each rank runs the forward and the backward of each microbatch. Every schedule computes the same gradients. They differ in how long the ranks sit idle (the [bubble](./01-how-it-works.md#the-problem-one-rank-works-the-others-wait)) and in how many microbatches a rank has to keep in memory.

```python
schedule = Schedule1F1B(stage, n_microbatches=8, loss_fn=loss_fn)                 # one stage per rank
schedule = ScheduleInterleaved1F1B(stages, n_microbatches=8, loss_fn=loss_fn)     # a list: several stages per rank
```

Outputs on this page: 4x Tesla T4 (`nccl`), torch 2.15. The timelines are a model, not a measurement: see [how to read them](#how-to-read-the-timelines). The snippets use the [topic setup](./02-usage.md#setup-for-the-snippets).

---

## All of them at a glance

For 4 ranks and 8 microbatches. "Idle" and "held" come from the timelines below.

| Class | Stages per rank | Order on a rank | Idle | Microbatches held, at most |
|---|---|---|---|---|
| [`ScheduleGPipe`](#gpipe) | 1 | all forwards, then all backwards | 27% | 8: all of them |
| [`Schedule1F1B`](#1f1b) | 1 | a few forwards, then backward, forward, backward, ... | 27% | 4, 3, 2, 1 (rank 0 to 3) |
| [`ScheduleInterleaved1F1B`](#interleaved-1f1b) | 1 or more | 1F1B over all its stages, earlier microbatch first | 16% | 5.5, 4.5, 3.5, 2.5 |
| [`ScheduleLoopedBFS`](#looped-bfs) | 1 or more | all microbatches through one stage, then the next stage | 16% | 8: all of them |
| [`ScheduleInterleavedZeroBubble`](#interleaved-zero-bubble) | 1 or more | backward split in two, the second half fills the gaps | 6% | 4 |
| [`ScheduleZBVZeroBubble`](#zbv-zero-bubble) | exactly 2 | the same idea, stages placed in a V | 6% | 4 |
| [`ScheduleDualPipeV`](#dualpipev) | exactly 2 | V placement, a forward paired with a backward | 6% | 4.5 |

The last five rows are for 2 stages per rank. "Held" counts whole microbatches: with two stages per rank, a microbatch that is alive in one of the two stages counts as a half.

---

## How to read the timelines

- One row per rank. One cell is one forward or backward of one microbatch through one stage. The number in the cell is the microbatch.
- Grey is idle time: the bubble.
- **The order of the cells is real.** It is the order the schedule classes of torch 2.15 produce (`schedule.pipeline_order`, and for 1F1B its execution loop).
- **The lengths are a model.** A forward takes 1 unit, a backward 2, and sending costs nothing. Each cell starts as early as its inputs allow. Real runs differ: see [Measured](#measured-on-4-t4s).
- The time axis is the same in every picture: 1 unit = one forward through everything a rank owns. So "done at 25.5" really is faster than "done at 33".

---

## One stage per rank

### GPipe

Fill, then drain: every rank does all its forwards, then all its backwards.

<img src="images/pp_timeline_gpipe.svg" alt="GPipe timeline for 4 ranks and 8 microbatches. Each rank runs forwards 0 to 7 in a row, each rank starting one unit after the previous one. Then each rank runs backwards 0 to 7 in a row, rank 3 first and rank 0 last. Rank 0 has a long idle gap between its last forward and its first backward. Done at 33." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

- The simplest schedule. Fine for forward-only work, where there is no backward to reorder.
- **Memory:** when the first backward starts, the activations of all 8 microbatches are alive on every rank. Cutting the batch into microbatches saved nothing.

### 1F1B

"One forward, one backward." After a short warm-up, a rank alternates: one backward, one forward, one backward, ...

<img src="images/pp_timeline_1f1b.svg" alt="1F1B timeline for 4 ranks and 8 microbatches. Rank 3 alternates from the start: forward 0, backward 0, forward 1, backward 1, and so on. Rank 2 first runs 2 forwards, rank 1 runs 3, rank 0 runs 4, and then each alternates one backward and one forward. At the end the remaining backwards run with gaps between them. Done at 33, the same as GPipe." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

- **The bubble is the same as GPipe's.** The step is not faster.
- **The memory is much lower.** Each backward frees a microbatch before the next forward adds one. Rank \\( r \\) never holds more than \\( P - r \\) microbatches, whatever \\( M \\) is.
- So with 1F1B you can raise \\( M \\) to shrink the bubble without paying for it in memory. That is why it is the usual default.

It needs at least as many microbatches as stages:

```python
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

blocks = make_blocks(4)
stage = PipelineStage(blocks[rank], rank, world_size, device)
try:
    Schedule1F1B(stage, n_microbatches=2, loss_fn=loss_fn)   # 2 microbatches, 4 stages
except ValueError as e:
    if rank == 0:
        show("ValueError:", " ".join(str(e).split()))
# [rank 0] ValueError: Number of microbatches (2) must be greater than or equal to the number of stages (4).
```

---

## Several stages per rank

The bubble is \\( P - 1 \\) "stage times" long. Make the stages shorter and the bubble gets shorter. So cut the model into more stages than there are ranks, and give every rank several of them. With 8 stages on 4 ranks, each stage is half as long and the bubble takes half as much time.

The price: a microbatch now crosses between ranks twice as often.

There are two ways to place the stages:

<img src="images/pp_stage_placement.svg" alt="Two ways to place 8 stages on 4 ranks. Loop: rank 0 has stages 0 and 4, rank 1 has 1 and 5, rank 2 has 2 and 6, rank 3 has 3 and 7. A microbatch goes through ranks 0, 1, 2, 3, jumps back to rank 0 and goes through 0, 1, 2, 3 again. The loss is on rank 3. V: rank 0 has stages 0 and 7, rank 1 has 1 and 6, rank 2 has 2 and 5, rank 3 has 3 and 4. A microbatch goes through ranks 0, 1, 2, 3 and comes back through 3, 2, 1, 0. The loss is on rank 0." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

| Placement | Rank `r` of `P` owns | Used by |
|---|---|---|
| loop | stages `r` and `r + P` | Interleaved 1F1B, Looped BFS, Interleaved Zero Bubble |
| V | stages `r` and `2P - 1 - r` | ZBV Zero Bubble, DualPipeV |

You build the stages for the rank yourself and pass them as a list. The schedule works out which neighbour each stage talks to. The three loop schedules also accept a list with a single stage (checked on CPU), so the zero bubble idea does not require two stages per rank.

### Interleaved 1F1B

1F1B with several stages per rank. When a rank could work on more than one of its stages, the **earlier microbatch** goes first.

<img src="images/pp_timeline_interleaved_1f1b.svg" alt="Interleaved 1F1B timeline for 4 ranks, 8 microbatches, 2 stages per rank. Cells are half as wide as in the single-stage pictures. Each rank runs forwards of microbatches 0 to 3 through its first stage, then through its second stage, and then mixes forwards of microbatches 4 to 7 with backwards. The idle gaps are short. Done at 28.5." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

- Done at 28.5 where 1F1B needs 33: the bubble halved.
- Memory is between GPipe and 1F1B.
- `n_microbatches` has to fit a rule: with `rounds = max(1, n_microbatches // P)`, it must be a multiple of `rounds`. For 4 ranks: 6, 8, 10, 12 work, 9 and 11 do not.

### Looped BFS

Breadth first: all microbatches go through one stage before the rank moves to its next stage.

<img src="images/pp_timeline_looped_bfs.svg" alt="Looped BFS timeline for 4 ranks, 8 microbatches, 2 stages per rank. Each rank runs all 8 forwards of its first stage, then all 8 forwards of its second stage, then all 8 backwards of its second stage in reverse order of microbatches, then all 8 backwards of its first stage. Done at 28.5." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

- The same bubble as Interleaved 1F1B, but all microbatches are alive at once, as in GPipe.
- A rank works through one stage at a time and rarely switches between them. My reading: that is the point when each stage's weights have to be fetched before it can run (stages wrapped in FSDP), because only the stages in use need their weights present. The multi-stage schedules have arguments for exactly this (`max_active_stages`, `unshard_lookahead`). From the docs, not run here.

---

## Zero bubble

A backward pass through a stage does two separate jobs:

| | Computes | Who is waiting for it |
|---|---|---|
| **I** | the gradient with respect to the stage's **input** | the stage before: it cannot start its own backward without it |
| **W** | the gradient with respect to the stage's **weights** | nobody, until the optimizer step |

The schedules so far do both together as one **B**. The zero bubble schedules do **I** first and send the result on at once. **W** is put off to a moment when the rank would otherwise be idle. The bubble gets filled with useful work.

### Interleaved Zero Bubble

Loop placement. `ScheduleInterleavedZeroBubble` is the ZB1P schedule of the zero bubble paper.

<img src="images/pp_timeline_zero_bubble.svg" alt="Interleaved Zero Bubble timeline for 4 ranks, 8 microbatches, 2 stages per rank. After the forwards of the first microbatches, each rank runs a dense mix of forwards, I cells and W cells with almost no idle time. A short idle gap remains near the start. Done at 25.5." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

### ZBV Zero Bubble

The same idea with the V placement. It needs exactly 2 stages per rank.

<img src="images/pp_timeline_zbv.svg" alt="ZBV Zero Bubble timeline for 4 ranks, 8 microbatches, 2 stages per rank in V placement. Forwards, I cells and W cells follow each other without gaps on every rank after its start. Done at 25.5." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

- Done at 25.5 where Interleaved 1F1B needs 28.5 and 1F1B 33.
- "Zero" only holds if a forward, an I and a W all take the same time. The class docstring says so itself, and real models are not like that.
- Activations must stay until **W** is done, not just until I. Peak memory is about 4 microbatches per rank here: flat across ranks, where 1F1B gives the last ranks less.

### DualPipeV

V placement again. In the steady phase a rank runs the forward of one microbatch and the backward of another as one paired action. It follows DualPipe from the DeepSeek-V3 report.

<img src="images/pp_timeline_dualpipev.svg" alt="DualPipeV timeline for 4 ranks, 8 microbatches, 2 stages per rank in V placement. After a warm-up of forwards and a few backwards split into I and W cells, each rank repeats pairs of one forward cell directly followed by one full backward cell of another microbatch. Near the end the remaining backwards are again split into I and W cells. Done at 25.5." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

It needs exactly 2 stages per rank and at least as many microbatches as stages (8 here).

> [!WARNING]
> None of the three schedules in this section accepts a stage module that went through `torch.compile`. They raise a `RuntimeError` when they are created (read in the source, not run here).

---

## All seven give the same gradients

Every schedule, on 4 ranks, against one process with the same weights and data:

```python
import torch.distributed.pipelining as pp
from torch.distributed.pipelining._utils import generate_stage_to_rank_mapping  # private helper: which rank owns which stage

SCHEDULES = [  # (class, stages per rank, how stages are placed on ranks)
    (pp.ScheduleGPipe, 1, "loop"), (pp.Schedule1F1B, 1, "loop"),
    (pp.ScheduleInterleaved1F1B, 2, "loop"), (pp.ScheduleLoopedBFS, 2, "loop"), (pp.ScheduleInterleavedZeroBubble, 2, "loop"),
    (pp.ScheduleZBVZeroBubble, 2, "v"), (pp.ScheduleDualPipeV, 2, "v"),
]

for cls, per_rank, style in SCHEDULES:
    num_stages = per_rank * world_size
    blocks = make_blocks(num_stages)

    # what one process computes with the same weights and data
    reference = nn.Sequential(*make_blocks(num_stages))
    ref_loss = loss_fn(reference(x), y)
    ref_loss.backward()

    owner = generate_stage_to_rank_mapping(world_size, num_stages, style=style)   # stage index -> rank
    mine = [s for s in range(num_stages) if owner[s] == rank]
    stages = [pp.PipelineStage(blocks[s], s, num_stages, device) for s in mine]
    schedule = cls(stages[0] if per_rank == 1 else stages, n_microbatches=8, loss_fn=loss_fn)

    losses = []
    schedule.step(x, target=y, losses=losses)

    diff = max((blocks[s][0].weight.grad - reference[s][0].weight.grad).abs().max() for s in mine)
    loss = torch.stack(losses).mean() if losses else torch.zeros((), device=device)   # only the owner of the last stage has losses
    dist.all_reduce(diff, op=dist.ReduceOp.MAX)   # worst rank
    dist.all_reduce(loss)                         # the one rank that has it
    if rank in (0, world_size - 1):
        show(f"{cls.__name__:29s} my stages {str(mine):6s} | loss {loss.item():.5f} (one process {ref_loss.item():.5f}) | max grad diff over all ranks {diff.item():.0e}")
# [rank 0] ScheduleGPipe                 my stages [0]    | loss 0.98920 (one process 0.98920) | max grad diff over all ranks 9e-10
# [rank 0] Schedule1F1B                  my stages [0]    | loss 0.98920 (one process 0.98920) | max grad diff over all ranks 9e-10
# [rank 0] ScheduleInterleaved1F1B       my stages [0, 4] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 0] ScheduleLoopedBFS             my stages [0, 4] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 0] ScheduleInterleavedZeroBubble my stages [0, 4] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 0] ScheduleZBVZeroBubble         my stages [0, 7] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 0] ScheduleDualPipeV             my stages [0, 7] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 3] ScheduleGPipe                 my stages [3]    | loss 0.98920 (one process 0.98920) | max grad diff over all ranks 9e-10
# [rank 3] Schedule1F1B                  my stages [3]    | loss 0.98920 (one process 0.98920) | max grad diff over all ranks 9e-10
# [rank 3] ScheduleInterleaved1F1B       my stages [3, 7] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 3] ScheduleLoopedBFS             my stages [3, 7] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 3] ScheduleInterleavedZeroBubble my stages [3, 7] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 3] ScheduleZBVZeroBubble         my stages [3, 4] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
# [rank 3] ScheduleDualPipeV             my stages [3, 4] | loss 0.98236 (one process 0.98236) | max grad diff over all ranks 5e-10
```

- The loss and all gradients match one process for every schedule.
- **With the V placement the last stage is on rank 0.** So rank 0 owns both the input and the loss, and `losses` and the output come back on rank 0.
- `generate_stage_to_rank_mapping` is a private helper (it may move). For two stages per rank it is the table [above](#several-stages-per-rank).

---

## The plan is data

A schedule object carries its plan in `pipeline_order`: for every rank, the list of actions in order.

```python
import torch.distributed.pipelining as pp

blocks = make_blocks(8)
stages = [pp.PipelineStage(blocks[s], s, 8, device) for s in (rank, rank + world_size)]   # two stages per rank
schedule = pp.ScheduleInterleaved1F1B(stages, n_microbatches=4, loss_fn=loss_fn)

if rank == 0:
    for r, actions in schedule.pipeline_order.items():     # the plan for every rank, known to every rank
        show(f"plan for rank {r}:", " ".join(str(a) if a is not None else "." for a in actions))
# [rank 0] plan for rank 0: 0F0 0F1 0F2 0F3 4F0 4F1 4F2 4F3 . . . . . . . 4B0 . 4B1 . 4B2 . 4B3 . 0B0 . 0B1 . 0B2 . 0B3
# [rank 0] plan for rank 1: . 1F0 1F1 1F2 1F3 5F0 5F1 5F2 5F3 . . . . 5B0 . 5B1 . 5B2 . 5B3 . 1B0 . 1B1 . 1B2 . 1B3
# [rank 0] plan for rank 2: . . 2F0 2F1 2F2 2F3 6F0 6F1 . . 6F2 6B0 6F3 6B1 . 6B2 . 6B3 . 2B0 . 2B1 . 2B2 . 2B3
# [rank 0] plan for rank 3: . . . 3F0 3F1 3F2 3F3 . 7F0 7B0 7F1 7B1 7F2 7B2 7F3 7B3 . 3B0 . 3B1 . 3B2 . 3B3
```

- An action reads `<stage><type><microbatch>`: `4F0` is "stage 4, forward, microbatch 0". Types: `F` forward, `B` backward, `I` and `W` the two halves of a backward.
- `.` is a planned idle slot.
- Every rank knows the plan of all ranks. From it the schedule works out who sends what to whom and when.

> [!NOTE]
> For the two single-stage classes, `pipeline_order` is only a description. `ScheduleGPipe` and `Schedule1F1B` run hand-written loops. In torch 2.15 the description of 1F1B is off by one on the last rank (it starts at microbatch 1). The execution is right, as the gradient check above shows.

---

## Measured on 4 T4s

Each rank owns 8 big layers (2048 x 2048). The batch has 8192 rows, cut into 16 microbatches. Peak GPU memory during a step, and time per step:

```python
import gc
import time

from torch import nn
import torch.distributed.pipelining as pp
from torch.distributed.pipelining._utils import generate_stage_to_rank_mapping

D, LAYERS_PER_RANK, BATCH, M = 2048, 8, 8192, 16          # every rank owns 8 big layers, 16 microbatches of 512 rows
loss_fn = nn.MSELoss()
torch.manual_seed(1)
x = torch.randn(BATCH, D, device=device)
y = torch.randn(BATCH, D, device=device)

SCHEDULES = [
    (pp.ScheduleGPipe, 1, "loop"), (pp.Schedule1F1B, 1, "loop"),
    (pp.ScheduleInterleaved1F1B, 2, "loop"), (pp.ScheduleLoopedBFS, 2, "loop"), (pp.ScheduleInterleavedZeroBubble, 2, "loop"),
    (pp.ScheduleZBVZeroBubble, 2, "v"), (pp.ScheduleDualPipeV, 2, "v"),
]

for cls, per_rank, style in SCHEDULES:
    num_stages = per_rank * world_size
    layers = LAYERS_PER_RANK // per_rank                   # same amount of model on every rank, whatever the schedule
    owner = generate_stage_to_rank_mapping(world_size, num_stages, style=style)
    mine = [s for s in range(num_stages) if owner[s] == rank]
    torch.manual_seed(0)
    modules = {s: nn.Sequential(*[m for _ in range(layers) for m in (nn.Linear(D, D), nn.Tanh())]).to(device) for s in mine}
    stages = [pp.PipelineStage(modules[s], s, num_stages, device) for s in mine]
    schedule = cls(stages[0] if per_rank == 1 else stages, n_microbatches=M, loss_fn=loss_fn)

    def step():
        for module in modules.values():
            module.zero_grad()
        schedule.step(x, target=y, losses=[], return_outputs=False)   # training does not need the outputs

    step()                                                 # warm-up: buffers get allocated on the first step
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    seconds = (time.perf_counter() - start) / 3

    peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**20], device=device)
    peaks = torch.empty(world_size, device=device)
    dist.all_gather_into_tensor(peaks, peak)
    if rank == 0:
        show(f"{cls.__name__:29s} peak MB per rank {[int(p) for p in peaks.tolist()]} | {seconds * 1000:.0f} ms per step")

    del schedule, stages, modules
    gc.collect()
    torch.cuda.empty_cache()

if rank == 0:
    weights = LAYERS_PER_RANK * (D * D + D) * 4 / 2**20
    show(f"for scale: weights of one rank {weights:.0f} MB, their gradients the same again, the batch x and y {2 * BATCH * D * 4 / 2**20:.0f} MB, one activation of one microbatch {BATCH // M * D * 4 / 2**20:.0f} MB")
# [rank 0] ScheduleGPipe                 peak MB per rank [896, 960, 960, 1028] | 496 ms per step
# [rank 0] Schedule1F1B                  peak MB per rank [544, 528, 492, 580] | 478 ms per step
# [rank 0] ScheduleInterleaved1F1B       peak MB per rank [660, 692, 660, 756] | 501 ms per step
# [rank 0] ScheduleLoopedBFS             peak MB per rank [916, 980, 980, 1044] | 614 ms per step
# [rank 0] ScheduleInterleavedZeroBubble peak MB per rank [636, 724, 748, 816] | 471 ms per step
# [rank 0] ScheduleZBVZeroBubble         peak MB per rank [672, 704, 768, 752] | 443 ms per step
# [rank 0] ScheduleDualPipeV             peak MB per rank [704, 688, 692, 636] | 566 ms per step
# [rank 0] for scale: weights of one rank 128 MB, their gradients the same again, the batch x and y 128 MB, one activation of one microbatch 4 MB
```

- **GPipe and Looped BFS are the most expensive**: all 16 microbatches are alive at once.
- **1F1B is the cheapest**, about 350 to 470 MB below GPipe on every rank. One microbatch costs about 32 MB of activations per rank here (8 layers, 4 MB each), so that is 11 to 15 microbatches fewer. The 1F1B rule (at most \\( P - r \\) alive, against all 16) predicts 12 to 15.
- **The others are in between.**
- **Time per step: do not read much into it.** This model is so small that most of a step is Python and communication overhead, not compute. The two zero bubble schedules were the fastest and Looped BFS the slowest, in three separate runs, and all seven are within 40% of each other. Measure your own model before choosing a schedule for speed.

---

## Which one

1. **Start with `Schedule1F1B`.** One stage per rank, the least memory, the fewest rules.
2. **Raise `n_microbatches`** until the bubble \\( (P - 1) / (M + P - 1) \\) is small. With 1F1B that costs no memory. It stops when a microbatch becomes too small to use the GPU well.
3. **Still too much idle time** (many stages, or the batch cannot be cut further): go to several stages per rank with `ScheduleInterleaved1F1B`.
4. **For the last bit of throughput**, try a zero bubble schedule or DualPipeV, if you do not use `torch.compile` on the stages.
5. **`ScheduleGPipe`** is for tests and for forward-only pipelines.

---

## Gotchas

- **Rules on `n_microbatches`.** 1F1B: at least the number of stages. DualPipeV: the same, and there the number of stages is twice the number of ranks. Interleaved 1F1B and Interleaved Zero Bubble: the multiple-of-rounds rule [above](#interleaved-1f1b). All raise `ValueError` when the schedule is created.
- **ZBV and DualPipeV need exactly 2 stages per rank**, and put the loss on rank 0.
- **More stages per rank means more hops.** The timelines count communication as free. On a slow network the extra hops can cost more than the smaller bubble saves.
- **The timelines assume balanced stages.** One slow stage stretches every row.
- **PyTorch has its own timeline drawer**, the private module `torch.distributed.pipelining._schedule_visualizer` (it needs matplotlib). The pictures on this page do not use it: they are drawn from `pipeline_order` directly.

---

## References

- [GPipe](https://arxiv.org/abs/1811.06965) and [PipeDream](https://arxiv.org/abs/1806.03377) (1F1B)
- [Megatron-LM](https://arxiv.org/abs/2104.04473): interleaved 1F1B
- [Breadth-First Pipeline Parallelism](https://arxiv.org/abs/2211.05953): Looped BFS
- [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241): ZB1P and ZBV
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437): DualPipe
- [`torch.distributed.pipelining` documentation (2.15)](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html)
