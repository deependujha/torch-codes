# Gotchas & Tuning

When DDP gives a speedup and when it does not, the tools for the common special cases, and the list of things that go wrong.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15. Two snippets ran on CPU instead and say so.

---

## Does it scale?

DDP adds one cost to every step: sending all the gradients. Whether that matters depends on how much **compute** a step has compared to how many **bytes of gradient** it sends. The benchmark below trains two very different models on 1, 2 and 4 GPUs, with the data already on the GPU so that only the training step is timed.

```python
# bench_ddp.py    run with:  torchrun --nproc-per-node=N bench_ddp.py [--model mlp]      N = 1, 2, 4
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend="nccl")
rank, world_size = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

batch = 128  # per rank
if "mlp" in sys.argv:  # little compute, 76M parameters: a lot of gradient to send per step
    model = nn.Sequential(nn.Linear(1024, 8192), nn.ReLU(), nn.Linear(8192, 8192), nn.ReLU(), nn.Linear(8192, 10))
    x = torch.randn(batch, 1024, device="cuda")
else:                  # a lot of compute, 0.4M parameters: almost nothing to send
    def conv(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))
    model = nn.Sequential(conv(3, 64), conv(64, 128), conv(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
    x = torch.randn(batch, 3, 64, 64, device="cuda")
y = torch.randint(0, 10, (batch,), device="cuda")  # the data already lives on the GPU: this times the training step only

ddp_model = DDP(model.cuda())
optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.01, momentum=0.9)


def step():
    optimizer.zero_grad()
    F.cross_entropy(ddp_model(x), y).backward()
    optimizer.step()


for _ in range(10):  # warm-up
    step()
torch.cuda.synchronize()
dist.barrier()
steps = 50
t0 = time.perf_counter()
for _ in range(steps):
    step()
torch.cuda.synchronize()
dist.barrier()
dt = time.perf_counter() - t0

if rank == 0:
    millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[rank 0] {world_size} GPU(s), {millions:.1f}M parameters: {steps * batch * world_size / dt:,.0f} samples/s, {dt / steps * 1000:.1f} ms per step")
dist.destroy_process_group()
```

A small convnet, 0.4M parameters:

```text
[rank 0] 1 GPU(s), 0.4M parameters: 3,320 samples/s, 38.6 ms per step
[rank 0] 2 GPU(s), 0.4M parameters: 6,532 samples/s, 39.2 ms per step
[rank 0] 4 GPU(s), 0.4M parameters: 12,996 samples/s, 39.4 ms per step
```

A wide MLP, 75.6M parameters:

```text
[rank 0] 1 GPU(s), 75.6M parameters: 4,828 samples/s, 26.5 ms per step
[rank 0] 2 GPU(s), 75.6M parameters: 2,532 samples/s, 101.1 ms per step
[rank 0] 4 GPU(s), 75.6M parameters: 4,396 samples/s, 116.5 ms per step
```

| | Convnet | Wide MLP |
|---|---|---|
| Gradient sent per step | 1.5 MB | 302 MB |
| Step time, 1 GPU → 4 GPUs | 38.6 → 39.4 ms | 26.5 → 116.5 ms |
| Throughput on 4 GPUs vs 1 | **3.9x** | **0.9x** (slower than one GPU) |

- **The convnet scales almost perfectly.** Its step is all compute, and there is almost nothing to send.
- **The MLP gets slower.** Each step sends 302 MB of gradients between cards that have no fast link to each other (a T4 has no NVLink), and that takes longer than the step's compute.

What to do when the network is the bottleneck:

- **More compute per sync.** A larger batch per rank makes each step do more work for the same bytes sent.
- **Send less often**: [gradient accumulation with `no_sync()`](./02-usage.md#gradient-accumulation).
- **Faster links.** The time to send depends on how the GPUs are connected (NVLink between cards, InfiniBand between machines). These numbers are for 4 T4s in one machine. Measure on your own hardware.

> [!TIP]
> Always run this kind of 1-vs-N benchmark before a long job. "4 GPUs" is not automatically "4x faster".

---

## BatchNorm

BatchNorm does two things that other layers do not, and DDP changes both:

1. **In train mode it normalises with the mean and variance of the batch.** Under DDP "the batch" is only this rank's batch.
2. **It keeps running statistics for eval mode.** They are buffers, not gradients, so DDP does not average them. It copies rank 0's to every rank at the start of every forward.

With 4 ranks and 16 samples per rank:

| | One GPU, batch 64 | DDP, plain BatchNorm | DDP, `SyncBatchNorm` |
|---|---|---|---|
| A train forward normalises with the statistics of | all 64 samples | this rank's 16 | all 64 |
| The running statistics come from | all 64 | rank 0's 16 only | all 64 |
| Communication added | | a small copy per forward | every forward and backward of every such layer |

### Plain BatchNorm, step by step

```text
one training step, on every rank

1. DDP copies rank 0's running statistics to every rank          all ranks equal
2. forward: BatchNorm normalises with this rank's batch,
            and updates the running statistics from it           all ranks different again
3. backward, optimizer step

next step, 1. again: what ranks 1, 2 and 3 added in step 2 is overwritten by rank 0's
```

So only rank 0's batches ever reach the running statistics that survive. This is measured in [How It Works](./01-how-it-works.md#buffers-are-different).

- **Usually this is fine.** With shuffled data and a large batch per GPU, rank 0's batches are a random quarter of the data, and 16 or more samples give good statistics.
- **It hurts when the batch per GPU is small** (detection, segmentation, video: 2 to 4 samples per GPU). The statistics of 2 samples are very noisy.
- Models with LayerNorm or GroupNorm have neither problem: those do not look across the batch and have no running statistics.

### `SyncBatchNorm`

It computes the batch statistics over the batches of **all** ranks, by communicating inside the forward:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
model = nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)  # swap every BatchNorm, before wrapping
ddp_model = DDP(model)

torch.manual_seed(100 + rank)
x = torch.randn(16, 4, device=device) + rank  # every rank sees data with a different mean
ddp_model(x)

show(type(model[1]).__name__, f"running_mean after one forward {model[1].running_mean[0].item():+.4f}")
# [rank 0] SyncBatchNorm running_mean after one forward -0.0600
# [rank 1] SyncBatchNorm running_mean after one forward -0.0600
# [rank 2] SyncBatchNorm running_mean after one forward -0.0600
# [rank 3] SyncBatchNorm running_mean after one forward -0.0600
```

Every rank has the same running mean, computed from all 64 samples.

- Convert **before** wrapping in DDP. `convert_sync_batchnorm` replaces every BatchNorm layer in the model.
- It needs a GPU. On CPU the DDP constructor raises `ValueError: SyncBatchNorm layers only work with GPU modules`.
- It adds communication to every forward and backward of every such layer. Use it when the batch per GPU is small. With a large batch per GPU, plain BatchNorm is fine.

### During evaluation

In eval mode BatchNorm uses the running statistics and no longer changes them. How you call the model still matters:

- **`ddp_model(x)` keeps copying rank 0's running statistics** to every rank before every forward, in eval mode and under `no_grad` too. The values no longer change, so the copy is wasted, but it is tiny next to the gradients sent in training.
- **`ddp_model.module(x)` sends nothing**, but then every rank uses its own statistics, and they differ a little. The last training forward updated them on every rank (step 2 in the trace above), and no later forward copied rank 0's over them. `eval()` freezes the statistics. It does not make them equal.

So: evaluate with `ddp_model(x)` by default. For a small validation set, running it on rank 0 alone with `ddp_model.module(x)` is exact and simple. With `SyncBatchNorm` the statistics are already the same on every rank, and it sends nothing in eval mode.

---

## Unused parameters

DDP waits for the gradient of **every** parameter before it finishes a step. A parameter that takes no part in the loss never gets one, so the step never finishes:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4)
        self.head_a = nn.Linear(4, 1)
        self.head_b = nn.Linear(4, 1)  # never used in forward: it never gets a gradient

    def forward(self, x):
        return self.head_a(self.body(x))


x = torch.randn(8, 4, device=device)

ddp_model = DDP(TwoHeads().to(device))
try:
    for _ in range(2):
        ddp_model(x).sum().backward()
except RuntimeError as e:
    if rank == 0:
        show("RuntimeError:", str(e)[:176], "...")

ddp_model = DDP(TwoHeads().to(device), find_unused_parameters=True)
for _ in range(2):
    ddp_model(x).sum().backward()
if rank == 0:
    show("with find_unused_parameters=True: ok, head_b.weight.grad is", ddp_model.module.head_b.weight.grad)
# [rank 0] RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. ...
# [rank 0] with find_unused_parameters=True: ok, head_b.weight.grad is None
```

The error only appears at the **second** forward, when DDP notices that the previous step never completed.

There are three fixes:

| Fix | What DDP does | Cost |
|---|---|---|
| Remove the parameter, or make it part of the loss | nothing special | none. The best fix when the parameter is simply dead |
| `find_unused_parameters=True` | after **every** forward, walks the autograd graph from the output to see which parameters are in it | slower, on every step |
| [`static_graph=True`](#static_graph) | works out which parameters are used **once**, at the first step, and reuses the answer | none after the first step, but you make a promise |

Which parameters are unused must be the same on every rank. A model that takes a different branch on different ranks sends different sets of gradients, and the ranks hang or fail.

---

## `static_graph`

`DDP(model, static_graph=True)` is a **promise** from you to DDP that the training graph is the same at every step. From the docstring, that means two things:

1. The set of used and unused parameters never changes.
2. How the graph is trained never changes: no control flow that depends on the step.

Most models keep this promise: a normal forward, the same layers every step. Models that break it use different parameters on different steps: layer drop / stochastic depth that skips whole layers, a multi-task model that trains one head per step, or a branch that depends on the input.

### What it gives

With the promise, DDP does not need to search the graph every step, so unused parameters cost nothing. Continuing the [snippet above](#unused-parameters):

```python
ddp_model = DDP(TwoHeads().to(device), static_graph=True)  # no find_unused_parameters
for _ in range(3):
    ddp_model(x).sum().backward()
if rank == 0:
    show("static_graph=True: 3 steps ok, head_b.weight.grad is", ddp_model.module.head_b.weight.grad)


class Switching(TwoHeads):  # breaks the promise: head_a on odd steps, head_b on even steps
    step = 0

    def forward(self, x):
        self.step += 1
        head = self.head_a if self.step % 2 else self.head_b
        return head(self.body(x))


ddp_model = DDP(Switching().to(device), static_graph=True)
try:
    for _ in range(2):
        ddp_model(x).sum().backward()
except RuntimeError as e:
    if rank == 0:
        show("RuntimeError:", e)
# [rank 0] static_graph=True: 3 steps ok, head_b.weight.grad is None
# [rank 0] RuntimeError: Your training graph has changed in this iteration, e.g., one parameter is unused in first iteration, but then got used in the second iteration. this is not compatible with static_graph set to True.
```

Output of this snippet: 4 CPU processes (`gloo`), torch 2.15.

- **The dead parameter is handled** without `find_unused_parameters`. With `static_graph=True` that flag no longer matters.
- **A broken promise is caught**, here at the second step, with a clear error. For such a model use `find_unused_parameters=True`.

It also makes some things work that plain DDP does not support (from the docstring, not run here):

- reentrant backward passes,
- activation checkpointing of the same layer more than once, or with unused parameters (only an issue for the old `use_reentrant=True` kind),
- parameters that are used outside of `forward`.

| | `find_unused_parameters=True` | `static_graph=True` |
|---|---|---|
| Used parameters may change between steps | yes | no, it raises |
| Cost | a graph search after every forward | none after the first step |
| Use when | the model really is dynamic | the model is fixed but has unused parameters, or needs one of the cases above |

### How the first step works

At step 1 DDP does not know yet which parameters are used, so it cannot send the gradients bucket by bucket during backward as usual. The first step is special (from the 2.15 source):

```text
step 1
  forward     DDP passes the output through _DDPSink, an autograd function that does nothing
  backward    ...reaches _DDPSink, which queues a callback: reducer._delay_all_reduce
              ...computes all the gradients, sends nothing
  end of      the callback runs: it notes which parameters got a gradient,
  backward    then sends all the gradients at once

step 2 on     the normal way: buckets are sent during backward, unused parameters are skipped
```

The thing to remember: **the first sync is triggered by `backward()` passing through the output of `ddp_model(...)`.**

### When backward runs inside forward

That trigger is missed when `backward()` is called **before the forward of the wrapper has returned**: the loss has not gone through `_DDPSink` yet, so nothing queues the callback.

This was a real bug in Lightning ([#21251](https://github.com/Lightning-AI/pytorch-lightning/pull/21251), fixed in October 2025). Lightning runs `training_step` inside the forward of the DDP wrapper:

```text
automatic optimization                     manual optimization
ddp forward:                               ddp forward:
    training_step returns the loss             training_step:
the loss goes through _DDPSink                     self.manual_backward(loss)    <- backward is here
Lightning calls loss.backward()                    opt.step()
    -> the callback runs -> synced         the forward returns: too late
```

With manual optimization and `DDPStrategy(static_graph=True)` the gradients were not synced, and nothing failed: every rank trained on its own gradient. The fix calls `reducer._delay_all_reduce()` by hand, once, after the first backward.

Reproduced here in plain PyTorch, with a module that calls `backward()` inside its `forward` and prepares the reducer the way Lightning does (4 CPU processes, private APIs, Lightning itself not run): with `static_graph=True` the gradients stayed different on every rank at every step. With one call to `reducer._delay_all_reduce()` after the first backward they were the same from step 1 on.

> [!NOTE]
> In a plain PyTorch loop this cannot happen: `loss.backward()` comes after `ddp_model(x)` has returned. It matters when a framework, or your own module, runs the backward inside the wrapped forward.

---

## `gradient_as_bucket_view`

`DDP(model, gradient_as_bucket_view=True)` makes DDP hold every gradient once instead of twice. It saves memory equal to the size of the gradients, which is the size of the model.

### Why the gradients exist twice

DDP sends the gradients in [buckets](./01-how-it-works.md#when-the-gradients-are-sent): one flat tensor per bucket, holding the gradients of several parameters back to back. By default a bucket is a **second copy**:

```text
gradient_as_bucket_view=False (default)       gradient_as_bucket_view=True

backward writes p.grad                        backward writes p.grad
copy p.grad into the bucket                   copy p.grad into the bucket, then p.grad becomes a view of the bucket
all_reduce the bucket                         all_reduce the bucket
copy the bucket back into p.grad              (nothing: p.grad already is the bucket)

kept until the next step:                     kept until the next step:
  p.grad and the bucket                         the bucket only
```

The steps are how DDP's reducer works as described in its docstrings. The reducer itself is compiled C++ and was not read for these notes. What was run is the snippet below.

With `True`, `p.grad` is a **view**: a tensor with no memory of its own that points at a part of the bucket. The `all_reduce` writes the averaged gradient into the bucket, so `p.grad` shows it with no copy back.

<img src="images/ddp_gradient_as_bucket_view.svg" alt="Two panels for one rank. Left, gradient_as_bucket_view=False: four separate gradient tensors of 128, 16, 64 and 4 numbers, and below them a bucket with the same four parts, with arrows copying in both directions. Memory: 212 plus 212 numbers. Right, gradient_as_bucket_view=True: only the bucket exists, and the four gradients point into it as views. Memory: 212 numbers." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

### Seeing it

The model has 4 parameters with 128 + 16 + 64 + 4 = 212 numbers, which fit in one bucket. After two training steps, look at where each `.grad` lives:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def grads_after_two_steps(**ddp_kwargs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).to(device)
    ddp_model = DDP(model, **ddp_kwargs)
    optimizer = torch.optim.SGD(ddp_model.parameters(), lr=0.1)
    x = torch.randn(8, 8, device=device)
    for _ in range(2):
        optimizer.zero_grad()
        ddp_model(x).sum().backward()
        optimizer.step()
    return [p.grad for p in model.parameters()]


for flag in (False, True):
    grads = grads_after_two_steps(gradient_as_bucket_view=flag)
    views = sum(g._base is not None for g in grads)
    storages = {g.untyped_storage().data_ptr() for g in grads}
    sizes = sorted({g.untyped_storage().nbytes() // 4 for g in grads})
    if rank == 0:
        show(f"gradient_as_bucket_view={flag}: {len(grads)} gradients, {views} are views, in {len(storages)} piece(s) of memory of", sizes, "numbers")

try:
    grads[0].detach_()
except RuntimeError as e:
    if rank == 0:
        show("detach_() on such a gradient: RuntimeError:", str(e)[:80])
# [rank 0] gradient_as_bucket_view=False: 4 gradients, 0 are views, in 4 piece(s) of memory of [4, 16, 64, 128] numbers
# [rank 0] gradient_as_bucket_view=True: 4 gradients, 4 are views, in 1 piece(s) of memory of [212] numbers
# [rank 0] detach_() on such a gradient: RuntimeError: Can't detach views in-place. Use detach() instead. If you are using DistributedD
```

Output of this snippet: 4 CPU processes (`gloo`), torch 2.15.

- **`False`: four separate tensors**, one per parameter. The bucket is a fifth one that this snippet cannot see.
- **`True`: all four gradients are views into one piece of memory of 212 numbers.** That piece is the bucket.
- **`g._base is not None`** is how to tell a view from a tensor that owns its memory.
- **The training loop does not change.** `zero_grad()`, `backward()`, `optimizer.step()` and gradient clipping all work as before (clipping was also run, not shown).

### What it saves, measured

A 403M-parameter model (1.50 GiB of weights) with AdamW on 4 T4s. The run is part of the [FSDP2 memory benchmark](../05-fsdp2/01-how-it-works.md#measured-memory-against-ddp), where the script is.

| | Peak memory per GPU | Time per step |
|---|---|---|
| `DDP(model)` | 9.00 GiB | 693 ms |
| `DDP(model, gradient_as_bucket_view=True)` | 7.50 GiB | 679 ms |

- **1.50 GiB less: exactly the size of the gradients**, as the docstring says.
- **About 2% faster in this run.** The copy from the bucket back into `.grad` is gone. A difference this small can also be noise.
- **7.50 GiB is still above the floor of 6.0 GiB** (weights + gradients + two AdamW tensors = 4x the model). Where the other 1.5 GiB goes was not looked into for these notes.

### Pros and cons

| For | Against |
|---|---|
| Saves memory equal to all the gradients: 1x the model | `grad.detach_()` raises. A view cannot be detached in place |
| Saves the copy from the bucket back into `.grad` | Gradients of one bucket share one piece of memory. Keeping a reference to one `.grad` keeps the whole bucket alive |
| No change to the training loop | |

Details:

- **Only very old code calls `detach_()` on a gradient.** `optimizer.zero_grad()` and `model.zero_grad()` do not: they ran fine above.
- **`zero_grad()` sets `.grad` to `None` by default**, which drops the view. At the next backward, autograd makes a new gradient tensor, and DDP copies it into the bucket and turns `.grad` into a view again. So the copy **into** the bucket stays, and the memory saving stays too, because the new tensor only lives for a moment. With `zero_grad(set_to_none=False)` the view survives and backward writes straight into the bucket. (From the docstring of `batched_grad_copy`, not measured here.)
- **The docstring says the gradients are views "after the first iteration"**, so measure the memory from the second step on. In the run above they were already views after the first step.
- **It does not change what is sent or the result.** The same buckets, the same `all_reduce`, the same gradients.

> [!TIP]
> Turn it on when DDP is close to the memory limit. It is the cheapest memory saving DDP has: one argument and no change to the loop. It does not change what DDP is: every rank still holds the full weights, gradients and optimizer state. When that does not fit, the answer is [FSDP2](../05-fsdp2/intro.md).

Related: `lazy_bucket_allocation=True` (see the [table below](#constructor-arguments)) attacks the same memory from the other side: it frees the buckets after backward instead of keeping them (from the docstring, not run here).

---

## Constructor arguments

From the 2.15 docstring. The first group is the one that matters in practice.

| Argument | Default | What it does |
|---|---|---|
| `find_unused_parameters` | `False` | see [above](#unused-parameters) |
| `static_graph` | `False` | promise that the graph and the used parameters never change. See [above](#static_graph) |
| `bucket_cap_mb` | 25 | size of a gradient bucket in MiB. See [the buckets](./01-how-it-works.md#when-the-gradients-are-sent) |
| `gradient_as_bucket_view` | `False` | make `.grad` a view into the bucket instead of a copy. Saves memory equal to the size of the gradients. See [above](#gradient_as_bucket_view) |
| `process_group` | the world | sync only inside this group |
| `init_sync` | `True` | send rank 0's weights to everyone in the constructor. With `False` you must guarantee equal weights yourself |
| `forward_sync_buffers` | `True` | send rank 0's buffers at every forward, [in eval mode too](#during-evaluation). With `False` nothing ever syncs the buffers. Replaces `broadcast_buffers`, deprecated since 2.13 |
| `skip_all_reduce_unused_params` | `False` | do not send unused parameters at all. They must be the same ones on every rank for the whole run |
| `batched_grad_copy` | `False` | copy gradients into a bucket in one batched op. Helps models with very many small parameters |
| `lazy_bucket_allocation` | `False` | allocate buckets only when needed and free them after backward |

---

## Gotchas

- **`.to(device)` first, then `DDP(model)`.** The wrapper takes the device from the module.
- **Save and call custom methods through `ddp_model.module`.** See [Usage](./02-usage.md#saving-and-loading).
- **A loss with `reduction="sum"` is not equivalent.** DDP averages over ranks, so the gradient is `world_size` times smaller than one process would get for the summed loss on the big batch. With the usual `mean` it is exact.
- **Change the weights the same way on every rank.** Nothing re-sends them after the constructor. A weight edited on rank 0 only stays different forever.
- **The same parameters, in the same order, on every rank.** Do not add or remove parameters after wrapping, and do not build the model differently per rank.
- **Every rank must run the same number of training steps.** A rank that runs out of batches early leaves the others waiting inside `backward()`. See [Data & Evaluation](./03-data-and-evaluation.md#when-the-size-does-not-divide).
- **The same random numbers on every rank.** With one global seed, every rank draws the same dropout masks and the same augmentations. Seed with `seed + rank` after the model is built if that matters. The weights are synced by the constructor anyway.
- **Activation checkpointing:** use `use_reentrant=False`, which works with DDP without limits. The old reentrant version only works without unused parameters and with each layer checkpointed once. ([Activation checkpointing notes](../../02-training-techniques/04-activation-checkpointing/intro.md).)
- **When one rank crashes, the others are killed.** The real error is in the output of the rank that failed first. `torchrun` prints it under "Root Cause".
- **DDP is not `nn.DataParallel`.** That older class uses one process and threads, and is slower. Use DDP even on a single machine.
- **It does not save memory.** Every rank has the full model, gradients and optimizer state, plus the buckets (a second copy of the gradients, unless [`gradient_as_bucket_view=True`](#gradient_as_bucket_view)). For that, see [FSDP2](../05-fsdp2/intro.md), where both are [measured side by side](../05-fsdp2/01-how-it-works.md#measured-memory-against-ddp).
