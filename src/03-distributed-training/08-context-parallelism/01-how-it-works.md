# How It Works

Context parallelism (CP) splits the **sequence** over the GPUs: with 4 ranks, each rank holds a quarter of the tokens of every sample, in every layer. Most layers then need no communication at all. Only attention has to talk to the other ranks.

```text
one sample, 16 tokens     [ t0 t1 t2 t3 | t4 t5 t6 t7 | t8 t9 t10 t11 | t12 t13 t14 t15 ]
                               rank 0        rank 1         rank 2            rank 3
```

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## Why

- **Long sequences fill the memory with activations.** Every layer keeps tensors of size `batch x sequence x hidden` alive for the backward pass (see [Activation Checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md)). Twice the sequence is twice the activation memory, and the attention scores grow with the square of it.
- **The other methods do not split the sequence.**

| Method | What is spread over the ranks |
|---|---|
| [DDP](../03-ddp/intro.md), [FSDP](../05-fsdp2/intro.md) | the samples of a batch (FSDP: also the weights) |
| [Tensor parallelism](../06-tensor-parallelism/intro.md) | the weights of a layer |
| Context parallelism | the tokens of a sequence |

With a batch of one very long sample, splitting the batch does nothing: the whole sample still sits on one GPU. CP is what makes a single long sequence fit.

---

## The idea

Cut every sample along the sequence dimension and give each rank one piece. Then go through the model layer by layer and ask: does this layer need tokens that live on another rank?

<img src="images/cp_sequence_split.svg" alt="A row of 16 tokens split over 4 ranks, 4 tokens each. Left: for embedding, norm and MLP every output token depends only on the input token at the same position, so no communication is needed. Right: for causal attention the output of token 9, which lives on rank 2, depends on the input tokens 0 to 9, which live on ranks 0, 1 and 2." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

| Layer | Works on | Needs other ranks? |
|---|---|---|
| Embedding, positional embedding | one token | no |
| LayerNorm, RMSNorm | one token | no |
| MLP / feed-forward | one token | no |
| Residual add | one token | no |
| **Attention** | **a token and all the tokens it attends to** | **yes** |
| Loss (cross entropy per token) | one token | no, only the final sum |

The same check in code. Every rank runs a layer on its own 4 tokens and compares with running it on all 16 tokens:

```python
from torch import nn

torch.manual_seed(0)
S, D = 16, 8
x = torch.randn(1, S, D, device=device)  # the full sequence, the same on every rank
mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)).to(device)
attn = nn.MultiheadAttention(D, num_heads=2, batch_first=True).to(device)

L = S // world_size
mine = slice(rank * L, (rank + 1) * L)  # this rank's 4 tokens
x_mine = x[:, mine]

with torch.no_grad():
    # run on the full sequence then cut out my tokens   vs   run on my tokens only
    mlp_ok = torch.allclose(mlp(x)[:, mine], mlp(x_mine), atol=1e-6)
    attn_ok = torch.allclose(attn(x, x, x)[0][:, mine], attn(x_mine, x_mine, x_mine)[0], atol=1e-6)
show("norm + MLP on my tokens only is correct:", mlp_ok, "| attention on my tokens only is correct:", attn_ok)
# [rank 0] norm + MLP on my tokens only is correct: True | attention on my tokens only is correct: False
# [rank 1] norm + MLP on my tokens only is correct: True | attention on my tokens only is correct: False
# [rank 2] norm + MLP on my tokens only is correct: True | attention on my tokens only is correct: False
# [rank 3] norm + MLP on my tokens only is correct: True | attention on my tokens only is correct: False
```

So CP comes down to one question: **how does attention get the tokens of the other ranks?**

---

## What attention needs

Attention computes, for every query token, a weighted average of the **values** of the tokens it may look at. The weights come from comparing the query with their **keys**.

- The **queries** can stay where they are: rank 2 only has to produce the outputs for its own tokens.
- The **keys and values** of all the other tokens have to come to rank 2.

There are two ways to get them there.

### All-gather

One [`all_gather`](../01-communication-primitives.md#all_gather) of the key and value blocks. Afterwards every rank holds all keys and values, and computes the attention of its own queries against them.

```text
before     rank r has  Q_r, K_r, V_r                (its own block)
all_gather rank r has  Q_r, K_0..K_3, V_0..V_3      (all keys and values)
attention  rank r computes  Q_r  against  all keys  -> the outputs for its own tokens
```

### A ring

The key/value blocks are passed around a ring. In each step every rank computes the attention of its queries against the **one block** it currently holds, then hands that block to the next rank. After as many steps as there are ranks, every query has seen every block.

<img src="images/cp_ring_steps.svg" alt="A grid with one column per rank and one row per step. In step 0 each rank r computes its queries Q r against its own key/value block KV r, with the causal mask. In step 1 each rank holds the block of the rank before it, in step 2 the block of two ranks before, in step 3 of three ranks before. Blocks that come from a later rank are dashed and marked skip, because with a causal mask their keys lie in the future." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

| | All-gather | Ring |
|---|---|---|
| Collectives per attention layer | 1 | N - 1 shifts |
| Keys and values on a rank during the forward pass | all of them | its own block and one visiting block |
| Data that moves in total | the same | the same |

The ring trades more, smaller communication steps for less memory. The all-gather is simpler: one transfer. PyTorch's implementation offers both and defaults to the all-gather ([Usage](./02-usage.md#choosing-how-the-blocks-travel)).

---

## Merging the blocks exactly

In the ring, a query sees the keys in several blocks, one after the other. But softmax has to be normalised over **all** keys at once. The trick that makes the ring exact:

For one query, let \\( s_j \\) be its score with key \\( j \\). Attention over a set of keys \\( A \\) is

\\[ o_A = \frac{1}{Z_A} \sum_{j \in A} e^{s_j} v_j \qquad \text{with} \qquad Z_A = \sum_{j \in A} e^{s_j} \\]

For two blocks \\( A \\) and \\( B \\) with no key in common, the result over both is just a weighted average of the two block results:

\\[ o_{A \cup B} = \frac{Z_A \cdot o_A + Z_B \cdot o_B}{Z_A + Z_B} \\]

So each step only has to keep two things per query: the output so far, and \\( \log Z \\) (the log-sum-exp of the scores, kept as a log so it does not overflow). No approximation is involved.

```python
import math

import torch

torch.manual_seed(0)
q = torch.randn(3, 8)                          # 3 queries
k, v = torch.randn(10, 8), torch.randn(10, 8)  # 10 keys and values


def attend(q, k, v):
    scores = q @ k.T / math.sqrt(q.shape[-1])
    return torch.softmax(scores, -1) @ v, torch.logsumexp(scores, -1, keepdim=True)


full, _ = attend(q, k, v)             # all 10 keys at once
out1, lse1 = attend(q, k[:6], v[:6])  # keys 0-5 only
out2, lse2 = attend(q, k[6:], v[6:])  # keys 6-9 only

lse = torch.logaddexp(lse1, lse2)     # log(Z1 + Z2)
merged = out1 * (lse1 - lse).exp() + out2 * (lse2 - lse).exp()

print("share of block 1, per query:", [round(w, 3) for w in (lse1 - lse).exp().flatten().tolist()])
print("merged == full:", torch.allclose(merged, full, atol=1e-6))
# share of block 1, per query: [0.391, 0.559, 0.573]
# merged == full: True
```

The attention kernels in PyTorch return this log-sum-exp next to the output, which is what the ring implementation merges with.

---

## Causal attention and load balancing

In a language model, token `i` may only look at tokens `0..i`. With contiguous blocks that makes the work very uneven:

- rank 0 holds the first tokens. They look at almost nothing.
- the last rank holds the last tokens. They look at everything.

<img src="images/cp_causal_balance.svg" alt="Two 16 by 16 causal attention masks, rows grouped by the rank that holds the query. Left, contiguous blocks: rank 0 has 10 needed query-key pairs, rank 1 has 26, rank 2 has 42, rank 3 has 58. Right, head-tail order where each rank holds 2 tokens from the front and 2 from the back of the sequence: every rank has 34 pairs." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The counts are printed by the snippet below.*

Every rank waits for the slowest one at the next collective, so the last rank sets the speed and the others idle.

The fix is to **reorder the tokens before cutting**. PyTorch's default is the *head-tail* order: cut the sequence into `2N` pieces and give rank `r` piece `r` from the front and piece `2N - 1 - r` from the back. An early piece (little work) is paired with a late piece (much work), and every rank ends up with the same amount.

```python
import torch
from torch.distributed.tensor.experimental._attention import _HeadTailLoadBalancer

S, N = 16, 4
mask = torch.ones(S, S).tril()  # mask[i, j] = 1: query i needs key j
order = _HeadTailLoadBalancer(S, N, "cpu")._generate_indices()[0]  # the permutation PyTorch uses

print("pairs per rank, contiguous:", [int(rows.sum()) for rows in mask.chunk(N)])
print("head-tail order:", order.tolist())
print("pairs per rank, head-tail: ", [int(rows.sum()) for rows in mask[order].chunk(N)])
# pairs per rank, contiguous: [10, 26, 42, 58]
# head-tail order: [0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9]
# pairs per rank, head-tail:  [34, 34, 34, 34]
```

Reordering is only allowed because the layers between attention do not care about the order of the tokens. Whatever **does** depend on the position has to be reordered in the same way: the labels, the position ids, the mask. More on that in [Gotchas](./03-gotchas-and-practice.md#gotchas).

> [!NOTE]
> In the ring picture above, a rank skips the blocks that come from a later rank. With the head-tail order no block is skipped completely any more. Each rank holds a front piece and a back piece, and for each visiting block it computes only the half that the mask allows.

---

## The backward pass

The gradient has to travel the same roads in the other direction.

- **Keys and values.** A key block was used by several ranks, so each of them has a gradient for it. These are summed and sent back to the rank that owns the block. For the all-gather this is a [`reduce_scatter`](../01-communication-primitives.md#reduce_scatter). For the ring, the gradients travel around the ring as well, and each rank adds its part on the way.
- **Weights.** CP does not split the weights: every rank holds a full copy. Each rank computes a gradient from **its** tokens only, which is just a share of the full gradient. The shares have to be combined over the ranks. That is the job of [DDP](../03-ddp/intro.md) or FSDP, so CP always runs together with one of them.

Both are shown with real code in [Usage](./02-usage.md#from-scratch).

---

## What it costs

With \\( N \\) ranks, sequence length \\( S \\), and everything else fixed:

| | One GPU | Context parallel, per rank |
|---|---|---|
| Activations of per-token layers | \\( S \\) tokens | \\( S / N \\) tokens |
| Attention scores | \\( S \times S \\) | \\( (S / N) \times S \\) |
| Keys and values held | \\( S \\) | all \\( S \\) (all-gather), or \\( 2 S / N \\) (ring) |
| Weights | 1 copy | 1 copy (CP does not shard them) |
| Communication per attention layer | none | keys and values forward, their gradients backward |

- **Memory** per rank drops close to \\( 1 / N \\), which is the point.
- **Compute** is split evenly, if the load is balanced.
- **Communication** grows with the sequence length, since every key and value crosses the link. CP wants a fast link between its ranks, so it is best kept inside one machine.
- **The result is the same** as on one GPU, up to floating point rounding.
