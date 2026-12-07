# How It Works

Tensor parallelism (TP) splits one layer's weight matrix over several GPUs. Each rank computes with its slice, and one collective at the right place puts the result together.

This page does it by hand first, on numbers small enough to check, then shows what PyTorch does with the same idea.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## What is being split

Data parallel and tensor parallel answer different questions.

| | Data parallel (DDP, FSDP) | Tensor parallel |
|---|---|---|
| Each rank computes with | all the weights of a layer | a slice of the weights of a layer |
| Each rank gets | its own batch | **the same batch** |
| More ranks give you | more samples per step | a bigger model per sample |
| What travels between ranks | gradients (DDP), weights and gradients (FSDP) | **activations** |
| When | once per step, or once per layer | inside the forward and backward of every block |

With FSDP the weights are stored in pieces, but a rank still gathers the whole layer to compute with it. So the layer, and everything it produces, must fit on one GPU. With TP that is no longer needed: the layer is never whole anywhere.

---

## The pair: column-wise, then row-wise

Take the smallest useful case: two `Linear` layers with an activation between them, which is exactly the MLP of a transformer block.

\\[ h = W_1 x \qquad a = \text{relu}(h) \qquad y = W_2 a \\]

Here \\( x \\) has 2 features, the hidden layer has 4 units, and \\( y \\) has 2 features. There are 4 ranks.

**Cut the first weight by output.** Each hidden unit is one row of \\( W_1 \\) times \\( x \\). The 4 hidden units do not depend on each other, so each rank can make one of them, if it has that row and \\( x \\).

**Cut the second weight by input.** The output is a sum with one term per hidden unit:

\\[ y = \sum_{r=0}^{3} W_2[:, r] \cdot a_r \\]

Term \\( r \\) needs only hidden unit \\( r \\) and column \\( r \\) of \\( W_2 \\). Rank \\( r \\) has both. So every rank computes one term, **its share** of \\( y \\), and nobody has needed anything from anybody yet.

**Add the shares.** That is an [`all_reduce`](../01-communication-primitives.md#all_reduce), and it is the only communication.

<img src="images/tp_weight_cut.svg" alt="Left: the first weight, 4 rows by 2 columns, with one row per rank. Each rank produces one of the 4 hidden units. Right: the second weight, 2 rows by 4 columns, with one column per rank. Each rank reads one of the 4 hidden units." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

> [!WARNING]
> **"Column-wise" and "row-wise" do not refer to the rows and columns of `nn.Linear.weight`.** The names come from the math convention \\( y = xW \\), where \\( W \\) is `(in, out)`. PyTorch stores the transpose, `(out, in)`. So:
>
> | Style | Splits the | In `nn.Linear.weight` that is |
> |---|---|---|
> | column-wise | **output** features | dim 0, the rows |
> | row-wise | **input** features | dim 1, the columns |
>
> Remember them by what they split: column-wise = output, row-wise = input.

### By hand

Plain tensors and one collective. Every rank creates the full weights only to slice its own piece out, so the snippet stays short:

```python
x = torch.tensor([[1.0, 2.0]], device=device)  # the input: the same on every rank
W1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]], device=device)  # (4, 2): 2 -> 4
W2 = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]], device=device)       # (2, 4): 4 -> 2

w1_mine = W1[rank : rank + 1]     # (1, 2)  ROW r of W1: the weights that produce hidden unit r
w2_mine = W2[:, rank : rank + 1]  # (2, 1)  COLUMN r of W2: the weights that read hidden unit r

h = x @ w1_mine.T       # (1, 1)  my one hidden unit
a = torch.relu(h)
share = a @ w2_mine.T   # (1, 2)  my share of the output

y = share.clone()
dist.all_reduce(y)      # the only communication: add the shares
show("hidden unit", h.tolist(), "| my share", share.tolist(), "| y", y.tolist())
# [rank 0] hidden unit [[1.0]] | my share [[1.0, 1.0]] | y [[6.0, 14.0]]
# [rank 1] hidden unit [[2.0]] | my share [[2.0, 4.0]] | y [[6.0, 14.0]]
# [rank 2] hidden unit [[3.0]] | my share [[3.0, 9.0]] | y [[6.0, 14.0]]
# [rank 3] hidden unit [[-1.0]] | my share [[0.0, 0.0]] | y [[6.0, 14.0]]
```

<img src="images/tp_pair_numbers.svg" alt="Four rows, one per rank. Every rank has x = 1, 2. Rank 0 has the row 1, 0 and makes hidden 1. Rank 1 has 0, 1 and makes 2. Rank 2 has 1, 1 and makes 3. Rank 3 has 1, -1 and makes -1, which ReLU turns into 0. Their columns of the second weight are 1,1 then 1,2 then 1,3 then 1,4, giving the shares 1,1 then 2,4 then 3,9 then 0,0. After the all_reduce every rank has y = 6, 14." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The numbers are the ones the snippet prints.*

Check it against one device: \\( h = (1, 2, 3, -1) \\), \\( a = (1, 2, 3, 0) \\), \\( y = (1+2+3+0,\ 1+4+9+0) = (6, 14) \\).

### The same thing with DTensor

A [DTensor](../02-device-mesh-and-dtensor.md#dtensor) carries its layout, so the two cuts are just two placements, and the layout of every result follows by itself. `calls` is a small helper that records which collectives DTensor runs. Its code is on the [next page](./02-usage.md#setup-for-these-pages).

```python
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
x = torch.tensor([[1.0, 2.0]], device=device)
W1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]], device=device)
W2 = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]], device=device)

x = distribute_tensor(x, mesh, [Replicate()])  # every rank has all of x
W1 = distribute_tensor(W1, mesh, [Shard(0)])   # column-wise: one row of the weight per rank
W2 = distribute_tensor(W2, mesh, [Shard(1)])   # row-wise: one column of the weight per rank

h = F.linear(x, W1)
a = torch.relu(h)
y = F.linear(a, W2)
before = list(calls)                               # collectives so far
out = y.redistribute(placements=[Replicate()])     # Partial -> Replicate

show("h", h.placements, h.to_local().tolist(), "| y", y.placements, y.to_local().tolist(),
     "| collectives before:", before, "after:", calls, "| out", out.to_local().tolist())
# [rank 0] h (Shard(dim=1),) [[1.0]] | y (Partial(sum),) [[1.0, 1.0]] | collectives before: [] after: ['all_reduce'] | out [[6.0, 14.0]]
# [rank 1] h (Shard(dim=1),) [[2.0]] | y (Partial(sum),) [[2.0, 4.0]] | collectives before: [] after: ['all_reduce'] | out [[6.0, 14.0]]
# [rank 2] h (Shard(dim=1),) [[3.0]] | y (Partial(sum),) [[3.0, 9.0]] | collectives before: [] after: ['all_reduce'] | out [[6.0, 14.0]]
# [rank 3] h (Shard(dim=1),) [[-1.0]] | y (Partial(sum),) [[0.0, 0.0]] | collectives before: [] after: ['all_reduce'] | out [[6.0, 14.0]]
```

Read the placements from left to right:

```text
x           Replicate      every rank has all of it
h = W1 x    Shard(1)       cut on the feature dim: one hidden unit per rank
a = relu    Shard(1)       elementwise, stays cut
y = W2 a    Partial(sum)   every rank has a share, the value is the sum
out         Replicate      after the all_reduce
```

No collective ran before `redistribute`. This is the whole of tensor parallelism: **weights as DTensors, and one `Partial -> Replicate` at the end of each pair.**

---

## Why the order is column, then row

Each kind of layer needs its input in one layout and produces its output in another:

| Layer | Needs its input as | Produces |
|---|---|---|
| column-wise `Linear` | `Replicate` (everyone has all of it) | `Shard(-1)` (cut on the last dim) |
| row-wise `Linear` | `Shard(-1)` | `Partial` (shares to be added) |

The output of a column-wise layer is exactly what a row-wise layer needs, so nothing has to be moved between them. One `all_reduce` after the row-wise layer makes the result `Replicate` again, which is what the next column-wise layer needs.

What may sit **between** the two: anything that treats each feature on its own, such as `relu`, `gelu` or dropout. It keeps the tensor cut the same way. An operation that mixes features (a `LayerNorm` over the hidden dim, a softmax over features) cannot run on a slice, and would force a gather first.

A transformer block has exactly two such pairs:

| Pair | Column-wise | Between | Row-wise |
|---|---|---|---|
| MLP | `fc1` | the activation | `fc2` |
| Attention | the q, k, v projections | attention itself, per head | the output projection |

---

## Attention: the heads are the slices

The q, k and v projections are cut by output. Their output dim is `heads x head_dim`, so with 8 heads and 4 ranks every rank gets the features of 2 whole heads.

Attention never mixes heads: each head computes its own scores from its own q and k, and its own output from its own v. So a rank can run complete attention for the heads it has. The heads only meet in the output projection, which reads all of them. That projection is cut by input, so again every rank computes a share, and one `all_reduce` adds them.

<img src="images/tp_block.svg" alt="One transformer block on 4 ranks. Attention half: the norm is full size on every rank, the q, k, v projections are column-wise, attention runs on a quarter of the heads, the output projection is row-wise, then an all_reduce. MLP half: the norm is full size, fc1 is column-wise, GELU runs on a quarter of the hidden units, fc2 is row-wise, then an all_reduce. The residual stream and the norms hold the full tensor on every rank." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

This only works when the cut falls **between** heads: the number of heads must be a multiple of the TP degree. See [Gotchas](./03-combining-and-gotchas.md#gotchas).

---

## Backward

Follow the gradient back through the pair. `x` is a plain tensor here, standing in for the output of an earlier layer:

```python
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
x = torch.tensor([[1.0, 2.0]], device=device, requires_grad=True)  # a plain tensor, as if it came from an earlier layer
W1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]], device=device)
W2 = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]], device=device)
W1 = distribute_tensor(W1, mesh, [Shard(0)]).requires_grad_()
W2 = distribute_tensor(W2, mesh, [Shard(1)]).requires_grad_()

x_rep = DTensor.from_local(x, mesh, [Replicate()])  # "every rank holds this same tensor"
y = F.linear(torch.relu(F.linear(x_rep, W1)), W2).redistribute(placements=[Replicate()])

calls.clear()
y.sum().backward()
show("backward ran:", calls, "| dL/dW1 (my row)", W1.grad.to_local().tolist(),
     "| dL/dW2 (my column)", W2.grad.to_local().tolist(), "| dL/dx", x.grad.tolist())
# [rank 0] backward ran: ['all_reduce'] | dL/dW1 (my row) [[2.0, 4.0]] | dL/dW2 (my column) [[1.0], [1.0]] | dL/dx [[6.0, 7.0]]
# [rank 1] backward ran: ['all_reduce'] | dL/dW1 (my row) [[3.0, 6.0]] | dL/dW2 (my column) [[2.0], [2.0]] | dL/dx [[6.0, 7.0]]
# [rank 2] backward ran: ['all_reduce'] | dL/dW1 (my row) [[4.0, 8.0]] | dL/dW2 (my column) [[3.0], [3.0]] | dL/dx [[6.0, 7.0]]
# [rank 3] backward ran: ['all_reduce'] | dL/dW1 (my row) [[0.0, 0.0]] | dL/dW2 (my column) [[0.0], [0.0]] | dL/dx [[6.0, 7.0]]
```

- **Weight gradients need no communication.** The gradient of rank `r`'s row of \\( W_1 \\) and of its column of \\( W_2 \\) depends only on things rank `r` already has. They come out cut the same way as the weights, so the optimizer on each rank updates its own slice.
- **The gradient of the input needs one `all_reduce`.** Every rank used \\( x \\) with a different slice of \\( W_1 \\), so every rank holds only a share of \\( \partial L / \partial x \\): `(2, 0)`, `(0, 3)`, `(4, 4)` and `(0, 0)`. They add up to `(6, 7)`.

It is the forward pass mirrored: forward ends with shares of the output, backward ends with shares of the input gradient.

---

## What is communicated, and when

For one pair with input and output of shape `(batch, sequence, dim)`:

| | Collective | Moves |
|---|---|---|
| Forward | 1 `all_reduce`, after the row-wise layer | a tensor of the output's size |
| Backward | 1 `all_reduce` for each column-wise layer that the input feeds | a tensor of the input's size |
| Weight gradients | none | |

Three things follow.

- **What travels is activations, not weights.** The size of the traffic grows with batch and sequence length, not with the size of the model.
- **It is in the middle of the computation.** A block cannot go on until its `all_reduce` is back. With DDP the gradient exchange can overlap with the rest of backward. Here the compute waits, twice per block in each direction.
- **Attention pays three times in backward** when q, k and v each convert their input on their own. That can be brought down to one. See [Usage](./02-usage.md#one-all_reduce-instead-of-three).

This is why TP is kept to GPUs with a fast link between them, in practice the GPUs of one machine. More on that in [Combining & Gotchas](./03-combining-and-gotchas.md#what-it-costs).

---

## What it saves, and what it does not

Measured on a 4-block transformer with `dim = 1024`, batch 8, sequence 256, one forward and backward (the code is in [Combining & Gotchas](./03-combining-and-gotchas.md#what-it-costs)):

| On one GPU | Whole model on that GPU | Tensor parallel over 4 |
|---|---|---|
| Weights held | 200.1 MB | 56.1 MB |
| Peak memory, forward + backward | 788.8 MB | 324.5 MB |
| Time per step | 158.1 ms | 101.6 ms |

| | Saved? |
|---|---|
| Weights of the layers in the plan | **Yes**: each rank holds `1 / TP` of them, and of their gradients and optimizer state |
| Activations inside a pair (MLP hidden, per-head q, k, v, attention scores) | **Yes**: `1 / TP` per rank |
| Compute of the matmuls in the plan | **Yes**: each rank does `1 / TP` of it |
| Activations between the pairs (residual stream, norm inputs and outputs) | **No**: full size on every rank |
| Layers that are not in the plan (norms, anything you leave out) | **No**: a full copy on every rank |

The fourth row is what [sequence parallelism](../07-sequence-parallelism/intro.md) fixes.

Next: [Usage](./02-usage.md).
