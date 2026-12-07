# How It Works

Sequence parallelism (SP) removes the copies that tensor parallelism leaves behind. It changes **where the activations live between the TP pairs**, and swaps one collective for two smaller ones.

It only exists together with [tensor parallelism](../06-tensor-parallelism/01-how-it-works.md). Read that first.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro, and the model and plan from the [TP usage page](../06-tensor-parallelism/02-usage.md#setup-for-these-pages). Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## What tensor parallelism leaves full-size

Inside a column-wise + row-wise pair each rank works on a slice of the features. But a pair ends with an `all_reduce`, and after it **every rank holds the complete output**. Everything between two pairs runs on that complete tensor, on every rank:

- the residual stream,
- the input and output of each norm,
- dropout, if there is any.

With 4 TP ranks there are 4 identical copies of those tensors, and each rank also keeps them for its backward pass. For a large model with long sequences this, and not the weights, is what fills the memory.

---

## The idea

Look at what the operations between the pairs do:

| Operation | Works on |
|---|---|
| `LayerNorm`, RMSNorm | each token by itself (it normalizes over the features of one token) |
| dropout | each element by itself |
| residual add | each element by itself |

None of them lets one token look at another. So a rank does not need all the tokens to run them. Give each rank a different **quarter of the sequence**, and together the ranks still compute everything, with no copies.

That is the placement [`Shard(1)`](../02-device-mesh-and-dtensor.md#the-three-placements) for a tensor of shape `(batch, sequence, dim)`: cut along dim 1.

Inside a pair it is different, and the whole sequence is needed again:

- **Attention** lets every token look at every other one. A rank that holds some of the heads needs q, k and v of **all** tokens for those heads.
- **The column-wise layer** of the MLP: a rank holds the weights of some hidden units and has to apply them to **every** token.

So the two cuts alternate. Outside a pair a rank has all the features of some tokens. Inside a pair it has some features of all the tokens. It never has everything.

---

## The communication: one `all_reduce` becomes two halves

With TP alone, a pair ends like this: every rank has a share of the output, and an [`all_reduce`](../01-communication-primitives.md#all_reduce) gives every rank the whole sum.

SP only wants a quarter of the tokens on each rank at that point. So it runs a [`reduce_scatter`](../01-communication-primitives.md#reduce_scatter) instead: add the shares, and each rank keeps only its part of the sum. The whole sequence is put together later, by an [`all_gather`](../01-communication-primitives.md#all_gather), right before the next column-wise layer needs it.

By hand, on a "sequence" of 4 numbers:

```python
# every rank holds a share of a sequence of 4 tokens: rank 0 has [1, 10, 100, 1000], rank 1 has [2, 20, 200, 2000], ...
share = (rank + 1.0) * torch.tensor([1.0, 10.0, 100.0, 1000.0], device=device)

# tensor parallel alone: one all_reduce. Every rank ends with the whole sequence
whole = share.clone()
dist.all_reduce(whole)

# sequence parallel: a reduce_scatter. Every rank keeps ONE token of the sum ...
piece = torch.empty(1, device=device)
dist.reduce_scatter_tensor(piece, share)

# ... and an all_gather later, at the point where the whole sequence is needed again
again = torch.empty(4, device=device)
dist.all_gather_into_tensor(again, piece)

show("all_reduce:", whole.tolist(), "| reduce_scatter:", piece.tolist(), "| then all_gather:", again.tolist())
# [rank 0] all_reduce: [10.0, 100.0, 1000.0, 10000.0] | reduce_scatter: [10.0] | then all_gather: [10.0, 100.0, 1000.0, 10000.0]
# [rank 1] all_reduce: [10.0, 100.0, 1000.0, 10000.0] | reduce_scatter: [100.0] | then all_gather: [10.0, 100.0, 1000.0, 10000.0]
# [rank 2] all_reduce: [10.0, 100.0, 1000.0, 10000.0] | reduce_scatter: [1000.0] | then all_gather: [10.0, 100.0, 1000.0, 10000.0]
# [rank 3] all_reduce: [10.0, 100.0, 1000.0, 10000.0] | reduce_scatter: [10000.0] | then all_gather: [10.0, 100.0, 1000.0, 10000.0]
```

<img src="images/sp_all_reduce_split.svg" alt="Four ranks each hold a share of 4 tokens: 1, 10, 100, 1000 on rank 0, twice that on rank 1, three times on rank 2, four times on rank 3. Path A, all_reduce: every rank ends with 10, 100, 1000, 10000. Path B, reduce_scatter: rank 0 holds 10, rank 1 holds 100, rank 2 holds 1000, rank 3 holds 10000. Then all_gather: every rank holds 10, 100, 1000, 10000 again." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The numbers are the ones the snippet prints.*

Both paths end with the same tensor. The difference is the time in between: with B, from the end of one pair to the start of the next, a rank holds a quarter of the tokens.

> [!NOTE]
> The [paper that introduced this](https://arxiv.org/abs/2205.05198) points out that an `all_reduce` is itself carried out as a `reduce_scatter` followed by an `all_gather`. So splitting it in two moves the same amount of data. (From the paper, not measured here.)

That paper is also where activation recomputation comes from: see [Activation Checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md). Both go after the same thing, activation memory.

---

## One block, step by step

<img src="images/sp_block.svg" alt="One transformer block on 4 ranks with tensor and sequence parallelism. Attention half: the norm works on a quarter of the sequence, an all_gather makes the sequence whole, the q, k, v projections are column-wise, attention runs on a quarter of the heads, the output projection is row-wise, a reduce_scatter leaves a quarter of the sequence. The MLP half has the same shape: norm, all_gather, fc1, GELU, fc2, reduce_scatter." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

The layouts through the attention half, with `N` TP ranks:

```text
where                    placement    one rank holds          
residual stream          Shard(1)     (B, T/N, D)     some tokens, all features
attn_norm                Shard(1)     (B, T/N, D)
   all_gather         -> Replicate    (B, T, D)       all tokens: attention needs them
wq, wk, wv               Shard(-1)    (B, T, D/N)     all tokens, some features (heads)
attention                Shard(-1)    (B, T, D/N)
wo                       Partial      (B, T, D)       a share of the output
   reduce_scatter     -> Shard(1)     (B, T/N, D)     some tokens again
+ residual               Shard(1)     (B, T/N, D)
```

The MLP half is the same with `fc1` and `fc2`.

What one rank really holds, with and without SP, for batch 2, sequence 8, `dim = 32` and 4 ranks:

```python
import copy
from collections import Counter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer(vocab=64, dim=32, n_heads=4, n_layers=2).to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)   # batch 2, sequence 8


def local_shapes(net):
    """Run one forward and record what THIS rank holds at four places of the first block."""
    seen, hooks = {}, []
    places = {"residual stream": "embed", "norm output": "blocks.0.attn_norm", "q inside attention": "blocks.0.attn.wq",
              "MLP hidden": "blocks.0.mlp.fc1"}
    for label, path in places.items():
        def hook(module, inputs, output, label=label):
            seen[label] = tuple((output.to_local() if isinstance(output, DTensor) else output).shape)
        hooks.append(net.get_submodule(path).register_forward_hook(hook))
    calls.clear()
    net(tokens)
    for h in hooks:
        h.remove()
    return seen, dict(Counter(calls))


tp_only = local_shapes(parallelize_module(copy.deepcopy(model), mesh, TP_PLAN))
with_sp = local_shapes(parallelize_module(copy.deepcopy(model), mesh, SP_PLAN))
if rank == 0:
    for name, (shapes, collectives) in (("tensor parallel", tp_only), ("+ sequence parallel", with_sp)):
        show(f"{name:20s}", " | ".join(f"{k} {v}" for k, v in shapes.items()))
        show(f"{name:20s} forward ran:", collectives)
# [rank 0] tensor parallel      residual stream (2, 8, 32) | norm output (2, 8, 32) | q inside attention (2, 8, 8) | MLP hidden (2, 8, 32)
# [rank 0] tensor parallel      forward ran: {'all_reduce': 4}
# [rank 0] + sequence parallel  residual stream (2, 2, 32) | norm output (2, 2, 32) | q inside attention (2, 8, 8) | MLP hidden (2, 8, 32)
# [rank 0] + sequence parallel  forward ran: {'reduce_scatter': 5, 'all_gather': 6}
```

- **Residual stream and norm output:** `(2, 8, 32)` becomes `(2, 2, 32)`. A quarter of the sequence.
- **Inside the pairs:** unchanged. `(2, 8, 8)` is all 8 tokens with 8 of the 32 features, `(2, 8, 32)` is all tokens with 32 of the 128 hidden units.
- **Collectives:** 4 `all_reduce` turned into 4 `reduce_scatter` + 4 `all_gather`. The fifth `reduce_scatter` belongs to the embedding and the last two `all_gather` to the output head. See the [plan](./02-usage-and-gotchas.md#the-plan).

---

## Backward

Backward mirrors forward. The gradient of an `all_gather` is a `reduce_scatter` (every rank used the whole sequence, so their gradients for it are shares to be added, and each rank keeps the part for its own tokens). The gradient of a `reduce_scatter` is an `all_gather`.

So the gradients between the pairs are cut along the sequence too, and the memory saving holds for the backward pass as well. The counts are on the [next page](./02-usage-and-gotchas.md#check-it-against-a-single-device).

---

## What it saves

The same measurement as on the TP pages: a 4-block transformer with `dim = 1024`, batch 8, sequence 256, one forward and backward per step. Here the embedding and the head are in the plan for both parallel runs, so the only difference between the last two columns is sequence parallelism. The code is on the [next page](./02-usage-and-gotchas.md#what-it-costs).

| On one GPU | Whole model on that GPU | Tensor parallel over 4 | + sequence parallel |
|---|---|---|---|
| Weights held | 200.1 MB | 50.1 MB | 50.1 MB |
| Peak memory, forward + backward | 788.8 MB | 311.4 MB | 265.3 MB |
| Time per step | 158.5 ms | 104.7 ms | 87.1 ms |

- **The weights do not change.** SP is about activations only.
- **Peak memory drops again**, because the tensors between the pairs and their gradients are now a quarter per rank.
- **One full-size tensor per pair stays**: the gathered input of the column-wise layers. They keep it for their weight gradient.
- **The step got a little faster here too.** The norms and the residual adds now run on a quarter of the tokens. Step times are from one run on shared GPUs, so read them as a rough ratio.

---

## Where it sits

| | Cuts | Where | Saves |
|---|---|---|---|
| [Tensor parallelism](../06-tensor-parallelism/intro.md) | the weights, by features | inside attention and the MLP | weights, and activations inside the pairs |
| Sequence parallelism | activations, by sequence | **between** the pairs: norms, dropout, residual | activations outside the pairs |
| [Context parallelism](../08-context-parallelism/intro.md) | activations, by sequence | the whole model, **including attention** | activation memory for very long sequences |

SP and context parallelism both cut the sequence, which makes them easy to confuse. SP gathers the full sequence back before every attention and MLP. Context parallelism never does: it changes how attention itself is computed.

Next: [Usage & Gotchas](./02-usage-and-gotchas.md).
