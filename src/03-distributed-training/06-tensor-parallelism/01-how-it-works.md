# How It Works

Tensor parallelism (TP) splits a layer's weight matrix over several GPUs. Each rank computes with its slice, and one collective puts the result together.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## What is being split

| | Data parallel (DDP, FSDP) | Tensor parallel |
|---|---|---|
| Each rank computes with | all the weights of a layer | a slice of the weights of a layer |
| Each rank gets | its own batch | **the same batch** |
| More ranks give you | more samples per step | a bigger model per sample |
| What travels between ranks | gradients (DDP), weights and gradients (FSDP) | **activations** |
| When | once per step, or once per layer | inside the forward and backward of every block |

FSDP also stores the weights in pieces, but a rank gathers the whole layer to compute with it. With TP the layer is never whole anywhere.

---

## The pair: column-wise, then row-wise

The unit of TP is two `Linear` layers with an elementwise activation between them: `y = fc2(relu(fc1(x)))`, the MLP of a transformer block. Here it is with 2 inputs, 4 hidden units, 2 outputs and 4 ranks.

<img src="images/tp_pair_animation.gif" width="720" alt="Animation in five steps. 1: on one device, x = 1, 2 times W1 gives the hidden units 1, 2, 3, 0 after ReLU, and those times W2 give y = 6, 14. 2: each of the 4 ranks gets one column of W1 and one row of W2. 3: column-wise, each rank makes its own hidden unit from x, and nothing is sent. 4: row-wise, each rank multiplies its hidden unit by its row of W2, giving the shares 1, 1 then 2, 4 then 3, 9 then 0, 0. 5: an all_reduce adds the shares, and every rank has y = 6, 14." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own animation, drawn as \\( y = xW \\). The numbers are the ones of the snippets below.*

1. Each rank gets a quarter of `fc1`, the weights that make one hidden unit, and a quarter of `fc2`, the weights that read that unit.
2. **Column-wise (`fc1`):** each rank makes its own hidden unit from the full input. Nothing is sent.
3. **Row-wise (`fc2`):** each rank multiplies its hidden unit by its piece of the weight. That is its share of the output.
4. One [`all_reduce`](../01-communication-primitives.md#all_reduce) adds the shares. It is the only communication.

> [!WARNING]
> **"Column-wise" and "row-wise" do not refer to the rows and columns of `nn.Linear.weight`.** The names come from the math convention \\( y = xW \\), where \\( W \\) is `(in, out)`. PyTorch stores the transpose, `(out, in)`. So:
>
> | Style | Splits the | In `nn.Linear.weight` that is |
> |---|---|---|
> | column-wise | **output** features | dim 0, the rows |
> | row-wise | **input** features | dim 1, the columns |
>
> Remember them by what they split: column-wise = output, row-wise = input.

The two styles on their own, drawn the way the names mean it:

<img src="images/tp_colwise_rowwise_equivalent.svg" alt="Two panels, each showing a matrix product on one device and the equivalent product on 4 ranks. Column-wise: x = 1, 2 times W1 with 2 rows and 4 columns gives h = 1, 2, 3, -1. On 4 ranks each rank holds one column of W1 and makes one hidden unit, with no communication. Row-wise: a = 1, 2, 3, 0 times W2 with 4 rows and 2 columns gives y = 6, 14. On 4 ranks each rank holds one hidden unit and one row of W2 and makes a share: 1, 1 then 2, 4 then 3, 9 then 0, 0. An all_reduce adds the shares into y = 6, 14 on every rank." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram, after the [tensor parallelism figure](https://huggingface.co/docs/text-generation-inference/en/conceptual/tensor_parallelism) in the Hugging Face TGI docs. The numbers are the ones of the snippet below.*

### By hand

Plain tensors and one collective:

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

### The same thing with DTensor

With [DTensor](../02-device-mesh-and-dtensor.md#dtensor) the two cuts are two placements, and the layout of every result follows by itself. `calls` records which collectives DTensor runs (its code is on the [next page](./02-usage.md#setup-for-these-pages)).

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

```text
x           Replicate      every rank has all of it
h = W1 x    Shard(1)       cut on the feature dim: one hidden unit per rank
a = relu    Shard(1)       elementwise, stays cut
y = W2 a    Partial(sum)   every rank has a share, the value is the sum
out         Replicate      after the all_reduce
```

No collective ran before `redistribute`. That is all of tensor parallelism: **weights as DTensors, and one `Partial -> Replicate` at the end of each pair.**

---

## Why the order is column, then row

| Layer | Needs its input as | Produces |
|---|---|---|
| column-wise `Linear` | `Replicate` (everyone has all of it) | `Shard(-1)` (cut on the last dim) |
| row-wise `Linear` | `Shard(-1)` | `Partial` (shares to be added) |

- The output of a column-wise layer is exactly the input a row-wise layer needs, so nothing moves between them.
- The `all_reduce` after the row-wise layer gives `Replicate` again, ready for the next column-wise layer.
- Between the two, only operations that treat each feature on its own are allowed (`relu`, `gelu`, dropout). One that mixes features (`LayerNorm`, a softmax over features) cannot run on a slice.

A transformer block has two such pairs:

| Pair | Column-wise | Between | Row-wise |
|---|---|---|---|
| MLP | `fc1` | the activation | `fc2` |
| Attention | the q, k, v projections | attention itself, per head | the output projection |

---

## Attention: the heads are the slices

The q, k and v projections are cut by output, and their output is `heads x head_dim`. With 8 heads and 4 ranks, every rank gets 2 whole heads.

Attention never mixes heads, so a rank runs complete attention for the heads it has. The heads meet only in the output projection, which is cut by input: every rank computes a share, and one `all_reduce` adds them.

<img src="images/tp_block.svg" alt="One transformer block on 4 ranks. Attention half: the norm is full size on every rank, the q, k, v projections are column-wise, attention runs on a quarter of the heads, the output projection is row-wise, then an all_reduce. MLP half: the norm is full size, fc1 is column-wise, GELU runs on a quarter of the hidden units, fc2 is row-wise, then an all_reduce. The residual stream and the norms hold the full tensor on every rank." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

The cut must fall **between** heads: the number of heads must be a multiple of the TP degree. See [Gotchas](./03-combining-and-gotchas.md#gotchas).

---

## Backward

The same pair, with `x` as a plain tensor standing in for the output of an earlier layer:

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

- **Weight gradients need no communication.** They depend only on what the rank already has, and come out cut the same way as the weights, so each rank's optimizer updates its own slice.
- **The gradient of the input needs one `all_reduce`.** Every rank used \\( x \\) with a different slice of the first weight, so it holds only a share of \\( \partial L / \partial x \\): `(2, 0)`, `(0, 3)`, `(4, 4)` and `(0, 0)`, which add up to `(6, 7)`.

Forward ends with shares of the output, backward ends with shares of the input gradient.

---

## What is communicated, and when

For one pair with input and output of shape `(batch, sequence, dim)`:

| | Collective | Moves |
|---|---|---|
| Forward | 1 `all_reduce`, after the row-wise layer | a tensor of the output's size |
| Backward | 1 `all_reduce` for each column-wise layer that the input feeds | a tensor of the input's size |
| Weight gradients | none | |

- **Activations travel, not weights.** The traffic grows with batch and sequence length, not with the size of the model.
- **The compute waits for it.** A block cannot go on until its `all_reduce` is back, twice per block in each direction. This is why TP is kept to GPUs with a fast link, in practice one machine. See [what it costs](./03-combining-and-gotchas.md#what-it-costs).
- **Attention pays three times in backward** when q, k and v each convert their input on their own. That can be brought down to [one](./02-usage.md#one-all_reduce-instead-of-three).

---

## What it saves, and what it does not

A 4-block transformer with `dim = 1024`, batch 8, sequence 256, one forward and backward ([code](./03-combining-and-gotchas.md#what-it-costs)):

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
