# How It Works

DDP is one idea: **N identical copies of the model, each on its own data, and one `all_reduce` on the gradients per step.** This page builds that by hand, then shows what the real class adds.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## The idea

1. Start N processes, one per GPU. Each builds the **same model with the same weights**.
2. Each process takes a **different batch**.
3. Each runs forward and backward on its own. Their gradients differ, because their data differs.
4. **Average the gradients over the processes.** Now every process holds the same gradient.
5. Each process runs its own optimizer step. Same weights + same gradient = same new weights.

<img src="images/ddp_training_step.svg" alt="One DDP training step on 4 ranks. Each rank has its own batch, runs forward and backward, and gets a different local gradient: 0.750, 1.001, -0.433, 1.957. An all_reduce that averages over the ranks runs inside backward. After it every rank holds 0.819. Each rank then calls optimizer.step, and the weights stay identical." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The numbers are the first gradient value in the snippet below.*

Nothing else is needed. No rank is the boss, and the weights are never sent around during training.

---

## DDP by hand

Steps 1 to 4 with the [`all_reduce`](../01-communication-primitives.md#all_reduce) from the first page:

```python
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)             # same seed: the same initial weights on every rank
model = nn.Linear(3, 1).to(device)

torch.manual_seed(100 + rank)    # different seed: every rank gets its own batch
x, y = torch.randn(8, 3, device=device), torch.randn(8, 1, device=device)

F.mse_loss(model(x), y).backward()  # a gradient from this rank's batch only
local = model.weight.grad.clone()

for p in model.parameters():        # the heart of DDP: average every gradient over the ranks
    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

fmt = lambda t: [round(v, 3) for v in t.flatten().tolist()]
show("local", fmt(local), "-> averaged", fmt(model.weight.grad))
# [rank 0] local [0.75, 3.088, -0.7] -> averaged [0.819, 0.725, -1.522]
# [rank 1] local [1.001, 0.466, -1.381] -> averaged [0.819, 0.725, -1.522]
# [rank 2] local [-0.433, -0.596, -2.206] -> averaged [0.819, 0.725, -1.522]
# [rank 3] local [1.957, -0.059, -1.801] -> averaged [0.819, 0.725, -1.522]
```

Four different gradients went in, one came out, the same on every rank.

## The same with `DistributedDataParallel`

Wrap the model. The explicit `all_reduce` disappears:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Linear(3, 1).to(device)
torch.manual_seed(100 + rank)
x, y = torch.randn(8, 3, device=device), torch.randn(8, 1, device=device)

# by hand, as above
F.mse_loss(model(x), y).backward()
by_hand = model.weight.grad.clone()
dist.all_reduce(by_hand, op=dist.ReduceOp.AVG)
model.zero_grad()

# with DDP: no collective in sight
ddp_model = DDP(model)
F.mse_loss(ddp_model(x), y).backward()  # the gradients are averaged inside backward()

fmt = lambda t: [round(v, 3) for v in t.flatten().tolist()]
show("DDP grad", fmt(model.weight.grad), "| same as by hand:", torch.allclose(model.weight.grad, by_hand))
# [rank 0] DDP grad [0.819, 0.725, -1.522] | same as by hand: True
# [rank 1] DDP grad [0.819, 0.725, -1.522] | same as by hand: True
# [rank 2] DDP grad [0.819, 0.725, -1.522] | same as by hand: True
# [rank 3] DDP grad [0.819, 0.725, -1.522] | same as by hand: True
```

- `DDP(model)` returns a wrapper. Call it like the model. The original is still there as `ddp_model.module`, and it is the same object as `model`, so `model.weight.grad` is the gradient DDP produced.
- **The averaging happens inside `loss.backward()`.** When `backward()` returns, the gradients are already the averaged ones. There is no extra call to make.

---

## Why the average is the right gradient

The average of the four gradients is exactly what **one** process would compute on all four batches together:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Linear(3, 1).to(device)
torch.manual_seed(100 + rank)
x, y = torch.randn(8, 3, device=device), torch.randn(8, 1, device=device)

ddp_model = DDP(model)
F.mse_loss(ddp_model(x), y).backward()

# what ONE process would compute on all 32 samples at once
all_x = torch.empty(world_size * 8, 3, device=device)
all_y = torch.empty(world_size * 8, 1, device=device)
dist.all_gather_into_tensor(all_x, x)
dist.all_gather_into_tensor(all_y, y)
single = nn.Linear(3, 1).to(device)
single.load_state_dict(model.state_dict())
F.mse_loss(single(all_x), all_y).backward()

show("4 ranks x 8 samples == 1 process x 32 samples:", torch.allclose(model.weight.grad, single.weight.grad, atol=1e-6))
# [rank 0] 4 ranks x 8 samples == 1 process x 32 samples: True
# [rank 1] 4 ranks x 8 samples == 1 process x 32 samples: True
# [rank 2] 4 ranks x 8 samples == 1 process x 32 samples: True
# [rank 3] 4 ranks x 8 samples == 1 process x 32 samples: True
```

This is the same fact that makes [gradient accumulation](../../02-training-techniques/05-gradient-accumulation.md#why-it-works) work: with a `mean` loss, the gradient of a big batch is the average of the gradients of its equal parts. Accumulation spreads the parts over time, DDP spreads them over GPUs.

\\[ \text{effective batch size} = \text{batch size per rank} \times \text{number of ranks} \\]

So DDP with 4 GPUs and batch 8 **is** training with batch 32. Everything that depends on the batch size (learning rate, steps per epoch) follows from that. See [Usage](./02-usage.md#batch-size-and-learning-rate).

---

## Keeping the copies identical

The whole scheme only works if the weights are the same on every rank, always.

**At the start.** The constructor sends rank 0's parameters and buffers to everyone. Here every rank deliberately initialises differently:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(rank)   # on purpose: different initial weights on every rank
model = nn.Linear(3, 1).to(device)
before = model.weight[0, 0].item()

ddp_model = DDP(model)    # sends rank 0's parameters and buffers to everyone

show(f"before {before:+.4f} -> after {model.weight[0, 0].item():+.4f}")
# [rank 0] before -0.0043 -> after -0.0043
# [rank 1] before +0.2975 -> after -0.0043
# [rank 2] before +0.1324 -> after -0.0043
# [rank 3] before -0.5724 -> after -0.0043
```

**During training.** Nothing re-sends the weights. They stay equal only because every rank applies the same update to the same weights. After 20 steps on different data:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
ddp_model = DDP(model)
optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

torch.manual_seed(100 + rank)  # every rank trains on different data
for step in range(20):
    x = torch.randn(32, 20, device=device)
    y = torch.randint(0, 2, (32,), device=device)
    optimizer.zero_grad()
    loss = F.cross_entropy(ddp_model(x), y)
    loss.backward()
    optimizer.step()

checksum = sum(p.double().sum().item() for p in model.parameters())
show(f"last local loss {loss.item():.4f} | sum of all weights {checksum:.6f}")
# [rank 0] last local loss 0.6973 | sum of all weights -3.439801
# [rank 1] last local loss 0.7429 | sum of all weights -3.439801
# [rank 2] last local loss 0.7116 | sum of all weights -3.439801
# [rank 3] last local loss 0.6767 | sum of all weights -3.439801
```

The local losses differ (different data). The weights do not.

> [!WARNING]
> Because nothing re-syncs the weights, anything that changes them on one rank only (a manual edit inside `if rank == 0:`, a different optimizer setting, a random op in the update that is seeded differently) makes the copies drift apart silently. Every rank must do the same thing to its weights.

---

## Buffers are different

Buffers (the running statistics of BatchNorm) are not gradients, so they are not averaged. At the start of every forward pass, **rank 0's buffers are copied to everyone**:

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)).to(device)
ddp_model = DDP(model)
bn = model[1]

torch.manual_seed(100 + rank)
x = torch.randn(16, 4, device=device) + rank  # every rank sees data with a different mean

ddp_model(x)  # train mode: every rank updates its own running statistics
after_first = bn.running_mean[0].item()

ddp_model.eval()
with torch.no_grad():
    ddp_model(x)  # at the start of every forward, rank 0's buffers are sent to everyone

show(f"running_mean after the first forward {after_first:+.4f} | at the next forward {bn.running_mean[0].item():+.4f}")
# [rank 0] running_mean after the first forward +0.0281 | at the next forward +0.0281
# [rank 1] running_mean after the first forward -0.0362 | at the next forward +0.0281
# [rank 2] running_mean after the first forward -0.0745 | at the next forward +0.0281
# [rank 3] running_mean after the first forward -0.1576 | at the next forward +0.0281
```

Each rank saw data with a different mean, so after the first forward their running means differ. At the next forward they are all overwritten by rank 0's.

> [!WARNING]
> With plain BatchNorm under DDP, the running statistics come from **rank 0's batches only**, and the normalisation inside each forward uses only the local batch. If that matters (small batch per GPU), use [`SyncBatchNorm`](./04-gotchas-and-tuning.md#batchnorm).

---

## When the gradients are sent

DDP does not wait for the end of backward and then send everything. It sends in pieces, **while backward is still running**:

- At construction the parameters are grouped into **buckets** (default 25 MiB each, `bucket_cap_mb`).
- DDP registers a hook on every parameter's gradient. (The mechanism is in [Core Autograd](../../01-concepts/04-core-autograd.md#distributed-training-techniques-and-autograd).)
- Backward computes gradients from the last layer to the first. When all gradients of a bucket are ready, its `all_reduce` starts, asynchronously.
- When backward is done, DDP waits for all buckets, then the averaged values are in `.grad`.

<img src="images/ddp_buckets.svg" alt="A timeline with two lanes. In the backward lane the gradients of layer 4, then layer 2, then layer 0 become ready. In the network lane, the all_reduce of bucket 0, which holds layers 4 and 2, runs while the gradients of layer 0 are still being computed. Then the all_reduce of bucket 1 runs. backward returns after both." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram, for the model in the snippet below.*

The buckets of a real model, with a tiny cap so that there are two:

```python
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

model = nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10)).to(device)
ddp_model = DDP(model, bucket_cap_mb=1)  # tiny buckets, to get more than one

for _ in range(3):  # after the first backward DDP rebuilds its buckets, in the order the gradients arrived
    F.cross_entropy(ddp_model(torch.randn(8, 256, device=device)), torch.randint(0, 10, (8,), device=device)).backward()

info = ddp_model._get_ddp_logging_data()  # private, only for looking
names = [name for name, _ in model.named_parameters()]
if rank == 0:
    for i, bucket in enumerate(info["rebuilt_per_bucket_param_indices"].split(", ")):
        show(f"bucket {i}:", [names[int(k)] for k in bucket.split()])
# [rank 0] bucket 0: ['4.bias', '4.weight', '2.bias', '2.weight']
# [rank 0] bucket 1: ['0.bias', '0.weight']
```

- The last layers come first: their gradients are ready first.
- This overlap of network and compute is why DDP is fast when it is fast. It is also why every rank must have the **same parameters in the same order**: the buckets have to match across ranks.

---

## What is sent, and what each rank holds

| When | What | Collective |
|---|---|---|
| once, in the constructor | parameters and buffers of rank 0 | `broadcast` |
| every backward | all gradients, in buckets | `all_reduce` (average) |
| every forward | buffers of rank 0 | `broadcast` |

Every rank holds a **full** copy of everything: the weights, the gradients, the optimizer state, plus the buckets used for sending (a second copy of the gradients, unless [`gradient_as_bucket_view=True`](./04-gotchas-and-tuning.md#gradient_as_bucket_view)). DDP does not make a model fit that did not fit before. (Measured next to FSDP in [FSDP2: How It Works](../05-fsdp2/01-how-it-works.md#measured-memory-against-ddp).)

In the words of the [DTensor page](../02-device-mesh-and-dtensor.md#redistribute): the weights are `Replicate`, the local gradients are `Partial`, and each step turns `Partial` into `Replicate` with an `all_reduce`. FSDP changes the first of these to `Shard`, which is where the memory saving comes from: [FSDP2](../05-fsdp2/intro.md).

---

## References

- [`DistributedDataParallel` documentation (2.15)](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)
- [DDP design note](https://docs.pytorch.org/docs/2.15/notes/ddp.html): the internals (written for v1.4, the principle is unchanged)
