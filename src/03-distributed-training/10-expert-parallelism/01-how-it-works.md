# How It Works

Expert parallelism (EP) is for mixture-of-experts (MoE) models. Each rank keeps a few of a layer's experts. A token usually needs experts that live on other ranks, so it travels to them, and the results travel back.

```text
tokens -> router -> all_to_all (dispatch) -> each rank runs its own experts -> all_to_all (combine) -> weighted sum
```

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## A mixture-of-experts layer

In a normal transformer block every token goes through the same MLP. An MoE layer replaces that one MLP by:

- **E experts**: E small MLPs, each with its own weights,
- **a router**: one linear layer that gives every token a score for every expert.

For each token, only the **K best-scoring experts** run, and their outputs are added up, weighted by the scores.

<img src="images/ep_moe_layer.svg" alt="Token 0 goes into the router, which produces one score per expert. Of the 8 experts only E3 and E5, the two with the highest scores, are run. Their outputs are multiplied by 0.28 and 0.31 and added to give the output for token 0. The other six experts are dashed: they do no work for this token." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. Token 0 of the snippet below.*

```python
import torch
import torch.nn.functional as F

E, K, D, T = 8, 2, 16, 6  # experts, experts per token, hidden size, tokens
g = torch.Generator().manual_seed(0)
gate = torch.randn(E, D, generator=g) / D**0.5       # the router: one row of weights per expert
w1 = torch.randn(E, D, 2 * D, generator=g) / D**0.5  # expert e is a small MLP with its own weights
w2 = torch.randn(E, 2 * D, D, generator=g) / D**0.5
x = torch.randn(T, D, generator=torch.Generator().manual_seed(100))  # 6 tokens

scores = torch.softmax(x @ gate.T, dim=-1)  # (T, E): how well each expert fits each token
weight, ids = scores.topk(K, dim=-1)        # keep the K best experts for every token

out = torch.zeros_like(x)
for t in range(T):
    for w, e in zip(weight[t], ids[t]):
        out[t] += w * (F.gelu(x[t] @ w1[e]) @ w2[e])  # only K of the E experts run for this token
    print(f"token {t}: experts {ids[t].tolist()}, weights {[round(v, 2) for v in weight[t].tolist()]}")
print("tokens per expert:", torch.bincount(ids.flatten(), minlength=E).tolist())
# token 0: experts [5, 3], weights [0.31, 0.28]
# token 1: experts [5, 3], weights [0.32, 0.16]
# token 2: experts [0, 3], weights [0.23, 0.22]
# token 3: experts [1, 4], weights [0.26, 0.2]
# token 4: experts [7, 0], weights [0.29, 0.24]
# token 5: experts [5, 3], weights [0.61, 0.15]
# tokens per expert: [2, 1, 0, 4, 1, 3, 0, 1]
```

- Every token picked its own 2 experts. Experts 2 and 6 got no token at all in this batch, expert 3 got four.
- **Why models are built this way:** the layer has the weights of 8 MLPs but spends the compute of 2 per token. The model can be much larger without each token costing more. As an example of the scale, the model in the [Domyn write-up](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch) has 951.9B parameters, of which 32.8B are active per token (384 routed experts, 8 per token).

---

## The problem

The experts are most of the model's weights. A token and the weights of its experts have to meet on one GPU. There are two ways to arrange that:

| | Who moves | What crosses the network |
|---|---|---|
| [FSDP](../05-fsdp2/intro.md) | the **weights** come to the tokens | every expert's weights are gathered on every rank, in every step |
| Expert parallelism | the **tokens** go to the weights | one row of `hidden` numbers per token and chosen expert, there and back |

With FSDP alone, each rank rebuilds **all** E experts, although its own tokens use each of them only a little. With expert parallelism an expert's weights stay on one rank for good and never move. A token is tiny next to an expert, so moving tokens is the cheaper direction.

So each rank **owns** `E / ranks` experts. In the examples of this topic: 8 experts on 4 ranks, rank `r` owns experts `2r` and `2r + 1`.

---

## The round trip of a token

Each rank starts with its own tokens (the batch is split over the ranks as in data parallel training) and the router, which is small and identical on every rank.

1. **Route.** Each rank scores its tokens and picks K experts per token. Local.
2. **Make rows.** One row per (token, chosen expert): a token with K = 2 becomes 2 rows. Sort the rows by expert, so the rows for the same rank lie next to each other.
3. **Exchange counts.** Tell every rank how many rows it is about to receive.
4. **Dispatch.** One [`all_to_all`](../01-communication-primitives.md#all_to_all): every row goes to the rank that owns its expert.
5. **Compute.** Each rank runs its own experts on the rows that arrived.
6. **Combine.** A second `all_to_all` in the other direction: every result goes back to the rank and the position it came from.
7. **Weighted sum.** Each rank adds up the K results of each of its tokens, weighted by the router scores.

<img src="images/ep_dispatch.svg" alt="Four ranks, each owning two of eight experts. Top row: the 12 rows each rank has to send, sorted by expert id and coloured by the rank that owns that expert. Rank 0 sends 3 rows to itself, 4 to rank 1, 4 to rank 2 and 1 to rank 3. Bottom row: after the all_to_all, rank 0 holds 8 rows, rank 1 holds 12, rank 2 holds 14 and rank 3 holds 14, each ordered by the rank they came from." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The numbers are printed by the snippet below.*

The numbers in the picture come from this: 6 tokens on each rank, 2 experts per token.

```python
E, K, D, T = 8, 2, 16, 6       # experts, experts per token, hidden size, tokens on each rank
e_local = E // world_size      # 2 experts per rank: rank r owns experts 2r and 2r + 1

gate = (torch.randn(E, D, generator=torch.Generator().manual_seed(0)) / D**0.5).to(device)  # the same router on every rank
x = torch.randn(T, D, generator=torch.Generator().manual_seed(100 + rank)).to(device)        # different tokens on every rank

ids = torch.softmax(x @ gate.T, dim=-1).topk(K, dim=-1).indices  # (T, K): the experts each token chose
owner = ids // e_local                                           # the rank that owns each chosen expert
show("experts chosen:", ids.tolist(), "| rows for rank 0, 1, 2, 3:", torch.bincount(owner.flatten(), minlength=world_size).tolist())
# [rank 0] experts chosen: [[5, 3], [5, 3], [0, 3], [1, 4], [7, 0], [5, 3]] | rows for rank 0, 1, 2, 3: [3, 4, 4, 1]
# [rank 1] experts chosen: [[4, 2], [1, 7], [0, 6], [5, 6], [3, 5], [5, 3]] | rows for rank 0, 1, 2, 3: [2, 3, 4, 3]
# [rank 2] experts chosen: [[3, 5], [7, 4], [6, 1], [6, 5], [6, 3], [6, 3]] | rows for rank 0, 1, 2, 3: [1, 3, 3, 5]
# [rank 3] experts chosen: [[5, 3], [1, 7], [3, 0], [6, 7], [7, 4], [5, 7]] | rows for rank 0, 1, 2, 3: [2, 2, 3, 5]
```

Read as a table of "from" and "to":

```text
              to rank 0   to rank 1   to rank 2   to rank 3
from rank 0       3           4           4           1
from rank 1       2           3           4           3
from rank 2       1           3           3           5
from rank 3       2           2           3           5
received          8          12          14          14
```

- **Every rank sends 12 rows**: 6 tokens times 2 experts.
- **What a rank receives depends on the router.** Rank 0 gets 8 rows of work, ranks 2 and 3 get 14. Nothing guarantees an even split. See [load imbalance](./03-in-practice-and-gotchas.md#load-imbalance).
- **Some rows stay at home**: 3 of rank 0's rows are for its own experts. They go through the same collective, with itself as the destination.

### Why the counts go first

In the [`all_to_all` example](../01-communication-primitives.md#all_to_all) on the primitives page every piece had the same size. Here every pair of ranks exchanges a different number of rows, and the numbers change with every batch. A rank cannot receive rows it has no buffer for, so each rank first tells the others how many rows are coming. That is step 3: a small, fixed-size `all_to_all` of integers, before the large one.

---

## The backward pass

Both `all_to_all`s are just rows changing place. In the backward pass the gradient of every row travels the same way back:

- the backward of **combine** sends the gradient of each result row to the expert's rank,
- the backward of **dispatch** sends the gradient of each input row back to the token's rank.

What this means for the weights:

| Weights | Where they live | Their gradient |
|---|---|---|
| An expert | on its owner only | **complete on the owner.** All rows that used the expert came to this rank, from every rank, so their gradients arrive here too. No gradient sync is needed inside the EP group |
| The router | a copy on every rank | each rank only has the share of its own tokens. It must be summed over the ranks, as in [DDP](../03-ddp/intro.md) |

Both are checked on the [next page](./02-from-scratch.md#check-it-against-one-process).

---

## What it costs

| | |
|---|---|
| Communication per MoE layer | 2 `all_to_all`s of `tokens x K` rows of `hidden` numbers, plus a small one for the counts. The same again in the backward pass |
| Expert weights that move | none |
| Memory for experts | `E / ranks` experts per rank instead of E |
| Compute per rank | whatever the router sends it: uneven |

- **The dispatch is on the critical path.** The experts cannot start before the rows arrive, and nothing else in the layer can run meanwhile. Unlike a weight all-gather it cannot be started early, because it needs the router's decision. This is why expert parallelism wants the fastest link available. See [In Practice](./03-in-practice-and-gotchas.md#keep-the-ep-group-inside-a-machine).
- **The result is exact.** Same output and same gradients as one process holding all experts.
