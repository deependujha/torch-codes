# From Scratch

Core PyTorch has no expert-parallel layer. This page builds one from [`all_to_all`](../01-communication-primitives.md#all_to_all) and checks it against a single process that holds all the experts: the output and every gradient must be the same.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`. Outputs: 4x Tesla T4 (`nccl`), torch 2.15. Everything here also runs on CPU (`gloo`).

---

## Setup for this page

Paste this after the section setup. The layer and the examples below go after it.

```python
import torch.nn.functional as F

N = world_size
E, K, D, T = 8, 2, 16, 6  # experts, experts per token (top-k), hidden size, tokens on each rank
e_local = E // N          # experts per rank: rank r owns experts r * e_local ... (r + 1) * e_local - 1
mine = slice(rank * e_local, (rank + 1) * e_local)


def tokens_of(r):
    """The tokens of rank r. Seeded by rank, so every rank can rebuild them for the check."""
    return torch.randn(T, D, generator=torch.Generator().manual_seed(100 + r)).to(device)


# All weights, the same on every rank. They exist to cut each rank's experts from, and for the check.
g = torch.Generator().manual_seed(0)
gate_all = (torch.randn(E, D, generator=g) / D**0.5).to(device)       # the router: one row per expert
w1_all = (torch.randn(E, D, 2 * D, generator=g) / D**0.5).to(device)  # expert e is a small MLP:
w2_all = (torch.randn(E, 2 * D, D, generator=g) / D**0.5).to(device)  #   x -> gelu(x @ w1[e]) @ w2[e]


def expert(x, w1, w2):
    return F.gelu(x @ w1) @ w2


def route(x, gate):
    """For every token: its K best experts and their weights. Both (T, K)."""
    weight, ids = torch.softmax(x @ gate.T, dim=-1).topk(K, dim=-1)
    return weight, ids


def moe_dense(x, gate, w1, w2):
    """The reference: one process holds all the experts."""
    weight, ids = route(x, gate)
    out = torch.zeros_like(x)
    for e in range(E):
        t, slot = (ids == e).nonzero(as_tuple=True)  # the tokens that chose expert e
        out = out.index_add(0, t, weight[t, slot, None] * expert(x[t], w1[e], w2[e]))
    return out


# The reference result for ALL tokens of ALL ranks, with gradients. Only possible because the example is tiny.
x_ref = torch.cat([tokens_of(r) for r in range(N)]).requires_grad_()
gate_ref, w1_ref, w2_ref = (t.clone().requires_grad_() for t in (gate_all, w1_all, w2_all))
out_ref = moe_dense(x_ref, gate_ref, w1_ref, w2_ref)
out_ref.pow(2).sum().backward()  # any loss will do
```

- **8 experts, 2 per rank, 2 experts per token, 6 tokens per rank.** The same numbers as on the [previous page](./01-how-it-works.md#the-round-trip-of-a-token).
- **Random numbers are drawn on the CPU with a fixed seed** and then moved to the device, so a CPU run and a GPU run see the same tokens and weights.
- **`gate_all`, `w1_all`, `w2_all` hold all the weights** only so that each rank can cut out its own experts, and for the reference. In real training a rank never allocates the experts of the others.
- **`moe_dense`** is the reference: a plain MoE layer on one process. It is run once over the tokens of all four ranks, with gradients.

---

## The layer

```python
class AllToAll(torch.autograd.Function):
    """send[j] rows go to rank j, recv[j] rows come from rank j. Backward: the same rows travel back."""

    @staticmethod
    def forward(ctx, rows, send, recv):
        ctx.send, ctx.recv = send, recv
        out = rows.new_empty(sum(recv), rows.shape[1])
        dist.all_to_all_single(out, rows.contiguous(), output_split_sizes=recv, input_split_sizes=send)
        return out

    @staticmethod
    def backward(ctx, grad):
        back = grad.new_empty(sum(ctx.send), grad.shape[1])
        dist.all_to_all_single(back, grad.contiguous(), output_split_sizes=ctx.send, input_split_sizes=ctx.recv)
        return back, None, None


def moe_ep(x, gate, w1, w2):
    """x: my tokens (T, D). gate: the router, the same on every rank. w1, w2: ONLY my experts."""
    # 1. Route. Local: the router is small and every rank has it.
    weight, ids = route(x, gate)  # (T, K)

    # 2. One row per (token, chosen expert), sorted by expert. Rows for the same rank are now next to each other.
    order = ids.flatten().argsort(stable=True)
    token_of_row = torch.arange(len(x), device=x.device).repeat_interleave(K)[order]
    rows = x[token_of_row]  # (T * K, D)

    # 3. Exchange the counts: every rank must know how many rows it will get, before the rows are sent.
    counts = torch.bincount(ids.flatten(), minlength=E)  # rows I have for each of the E experts
    incoming = torch.empty_like(counts)
    dist.all_to_all_single(incoming, counts)             # the part of `counts` about rank j's experts goes to rank j
    incoming = incoming.view(N, e_local)                 # incoming[s, j]: rows that rank s has for my j-th expert
    send = counts.view(N, e_local).sum(1).tolist()       # rows I send to each rank
    recv = incoming.sum(1).tolist()                      # rows I receive from each rank

    # 4. Dispatch: the rows travel to the ranks that own their experts.
    got = AllToAll.apply(rows, send, recv)               # (sum(recv), D), ordered by sender, then by expert

    # 5. Run my experts on the rows that arrived.
    expert_of_got = torch.arange(e_local, device=x.device).repeat(N).repeat_interleave(incoming.flatten())
    done = torch.zeros_like(got)
    for j in range(e_local):
        i = (expert_of_got == j).nonzero().flatten()
        done = done.index_add(0, i, expert(got[i], w1[j], w2[j]))

    # 6. Combine: every row goes back to the rank it came from, in the order it was sent.
    back = AllToAll.apply(done, recv, send)              # (T * K, D), the same order as `rows`

    # 7. For every token, the weighted sum of its K results.
    out = torch.zeros_like(x).index_add(0, token_of_row, weight.flatten()[order, None] * back)
    return out, send, recv
```

Step by step, for rank 0 (its numbers are in the [picture](./01-how-it-works.md#the-round-trip-of-a-token) of the previous page):

| Step | What rank 0 holds afterwards |
|---|---|
| 1. route | `ids`: the 2 experts of each of its 6 tokens |
| 2. rows | 12 rows, sorted by expert: `0 0 1 3 3 3 3 4 5 5 5 7` |
| 3. counts | `send = [3, 4, 4, 1]`, `recv = [3, 2, 1, 2]` |
| 4. dispatch | 8 rows for experts 0 and 1, from all four ranks |
| 5. experts | 8 result rows |
| 6. combine | its own 12 rows again, now holding the experts' results |
| 7. weighted sum | 6 output tokens |

- **`AllToAll`** wraps `dist.all_to_all_single` so autograd can pass through it. Its backward is the same exchange with `send` and `recv` swapped: the gradient of every row goes back to where the row came from.
- **Sorting by expert (step 2) does two jobs.** The rows for one destination rank become one contiguous slice, which is what `all_to_all_single` sends. And on arrival the rows of each sender are already grouped by expert.
- **The count exchange (step 3) is a collective without gradients.** `counts` has one entry per expert. Cut into 4 equal slices, slice `j` is exactly "my rows for the experts of rank `j`", so a plain `all_to_all_single` delivers every slice to the rank it is about.
- **Step 6 needs no bookkeeping.** `all_to_all` keeps the order inside every slice, so the results come back in the order the rows were sent. `token_of_row` from step 2 still tells which token each row belongs to.

---

## Check it against one process

```python
x = tokens_of(rank).requires_grad_()
gate = gate_all.clone().requires_grad_()
w1 = w1_all[mine].clone().requires_grad_()  # this rank holds 2 of the 8 experts
w2 = w2_all[mine].clone().requires_grad_()

out, send, recv = moe_ep(x, gate, w1, w2)
out.pow(2).sum().backward()                 # the loss of my tokens

gate_sum = gate.grad.clone()
dist.all_reduce(gate_sum)                   # the router is replicated: its gradient is summed like in DDP

my_rows = slice(rank * T, (rank + 1) * T)   # where my tokens sit in the reference
same = lambda a, b: torch.allclose(a, b, atol=1e-5)
show("rows sent to each rank", send, "| received from each rank", recv, f"= {sum(recv)} rows for my experts")
show("output", same(out, out_ref[my_rows]), "| dx", same(x.grad, x_ref.grad[my_rows]),
     "| d(my experts)", same(w1.grad, w1_ref.grad[mine]) and same(w2.grad, w2_ref.grad[mine]),
     "| d(router) summed over ranks", same(gate_sum, gate_ref.grad))
# [rank 0] rows sent to each rank [3, 4, 4, 1] | received from each rank [3, 2, 1, 2] = 8 rows for my experts
# [rank 0] output True | dx True | d(my experts) True | d(router) summed over ranks True
# [rank 1] rows sent to each rank [2, 3, 4, 3] | received from each rank [4, 3, 3, 2] = 12 rows for my experts
# [rank 1] output True | dx True | d(my experts) True | d(router) summed over ranks True
# [rank 2] rows sent to each rank [1, 3, 3, 5] | received from each rank [4, 4, 3, 3] = 14 rows for my experts
# [rank 2] output True | dx True | d(my experts) True | d(router) summed over ranks True
# [rank 3] rows sent to each rank [2, 2, 3, 5] | received from each rank [1, 3, 5, 5] = 14 rows for my experts
# [rank 3] output True | dx True | d(my experts) True | d(router) summed over ranks True
```

- **The output is the same** as with all experts on one process.
- **`dx`**: the gradient of the tokens came back through both `all_to_all`s.
- **`d(my experts)`**: the gradient of an expert is complete on its owner, with no extra collective. Rank 0's experts were used by rows from all four ranks, and the gradients of those rows arrived with the backward of combine.
- **`d(router)`**: the router is a copy on every rank, so each rank holds only the share of its own tokens. After the `all_reduce` the sum matches the reference.
- **The load is uneven**: 8, 12, 14 and 14 rows.

> [!WARNING]
> `backward()` runs collectives here: the backward of each `AllToAll`. Every rank has to call it, including a rank that received no rows.

---

## Training with it

Each rank optimises its own experts and its own copy of the router:

```python
gate = gate_all.clone().requires_grad_()    # the router: a copy on every rank
w1 = w1_all[mine].clone().requires_grad_()  # my 2 experts
w2 = w2_all[mine].clone().requires_grad_()
optimizer = torch.optim.SGD([gate, w1, w2], lr=0.02)

x = tokens_of(rank)            # my tokens
target = tokens_of(rank + 50)  # something for the layer to fit

for step in range(5):
    optimizer.zero_grad()
    out, _, _ = moe_ep(x, gate, w1, w2)
    loss = F.mse_loss(out, target, reduction="sum")
    loss.backward()
    dist.all_reduce(gate.grad)  # the router is replicated: add up its gradient over the ranks
    optimizer.step()            # the experts need no sync: their gradient is already complete

    total = loss.detach().clone()
    dist.all_reduce(total)
    if rank == 0:
        show(f"step {step}: loss {total.item():.2f}")

show(f"router checksum after training: {gate.sum().item():.5f}")
# [rank 0] step 0: loss 483.65
# [rank 0] step 1: loss 389.43
# [rank 0] step 2: loss 298.83
# [rank 0] step 3: loss 208.24
# [rank 0] step 4: loss 154.52
# [rank 0] router checksum after training: 1.67812
# [rank 1] router checksum after training: 1.67812
# [rank 2] router checksum after training: 1.67812
# [rank 3] router checksum after training: 1.67812
```

- **One line more than a normal loop**: the `all_reduce` of the router's gradient. Without it the four router copies would drift apart, because each rank would update its copy with the gradient of its own tokens only.
- **Nothing is done for the experts.** Each one lives on a single rank and its gradient is already complete there.
- **The router copies stay identical**: the same checksum on every rank after 5 steps.
- In a full model nobody syncs the router by hand. Everything that is replicated (the router, attention, shared experts) is under [DDP](../03-ddp/intro.md) or [FSDP](../05-fsdp2/intro.md), which does it.

---

## When the router is not kind

Nothing forces the router to spread the rows evenly. Give every rank tokens that look alike, and they all pick the same experts:

```python
# Tokens that look alike: every token on every rank is a small variation of one token.
x = tokens_of(0)[:1] + 0.05 * tokens_of(rank)

out, send, recv = moe_ep(x, gate_all, w1_all[mine], w2_all[mine])
show("rows sent to each rank", send, "| rows that arrived for my experts:", sum(recv))
# [rank 0] rows sent to each rank [0, 6, 6, 0] | rows that arrived for my experts: 0
# [rank 1] rows sent to each rank [0, 6, 6, 0] | rows that arrived for my experts: 24
# [rank 2] rows sent to each rank [0, 6, 6, 0] | rows that arrived for my experts: 24
# [rank 3] rows sent to each rank [0, 6, 6, 0] | rows that arrived for my experts: 0
```

- All 48 rows go to two ranks. Ranks 1 and 2 do all the expert work and need the memory for 24 rows each. Ranks 0 and 3 wait.
- The layer still works when a rank receives nothing: empty slices are fine for `all_to_all_single`.
- A real router is trained to avoid this, but it is never perfectly even. Sizing the buffers for it is one of the main practical problems of expert parallelism: see [load imbalance](./03-in-practice-and-gotchas.md#load-imbalance).

---

## What a real implementation adds

The layer above is correct, and slow on purpose. The steps are the same in production code. What changes:

- **All of a rank's experts run in one grouped matrix multiply** instead of the Python loop of step 5. For that the arrived rows are first reordered from "by sender, then expert" to "by expert".
- **The count exchange needs the sizes on the CPU**, to size the receive buffer. That forces the program to wait for the GPU in the middle of every MoE layer. Faster communication libraries avoid it with fixed-size buffers.
- **Shared experts**: many models also have experts that every token uses. They are ordinary dense layers and take no part in the dispatch.

How TorchTitan handles each of these is on the [next page](./03-in-practice-and-gotchas.md).
