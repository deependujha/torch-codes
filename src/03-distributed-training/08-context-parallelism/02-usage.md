# Usage

Two parts. First, context-parallel attention **from scratch**: nothing but the collectives, checked against one process, forward and backward. Then the experimental **PyTorch API**, which does the same thing behind `F.scaled_dot_product_attention`.

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`. Outputs: 4x Tesla T4 (`nccl`), torch 2.15. The from-scratch part also runs on CPU (`gloo`). The PyTorch API needs GPUs.

---

## From scratch

### Setup for this part

Paste this after the section setup. Each of the three examples below goes after it.

```python
import math

import torch.nn.functional as F

N = world_size
B, H, S, D = 2, 2, 16, 8  # batch, heads, sequence length, head dim
L = S // N                # tokens per rank
mine = slice(rank * L, (rank + 1) * L)  # this rank's tokens

# The same full q, k, v on every rank. They exist only to cut the blocks from and to check the result.
# In real training nobody holds them: every rank computes its q, k, v block from its own tokens.
torch.manual_seed(0)
q_full, k_full, v_full, w_full = (torch.randn(B, H, S, D, device=device) for _ in range(4))

# single-process reference: causal attention over the full sequence, and its gradients
q_ref, k_ref, v_ref = (t.clone().requires_grad_() for t in (q_full, k_full, v_full))
out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True)
(out_ref * w_full).sum().backward()  # w_full: fixed numbers that turn the output into a loss


def attend(q, k, v, mask=None):
    """Attention of q over ONE block of keys. Returns the output and the log of the softmax denominator."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])  # (B, H, len(q), len(k))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v, torch.logsumexp(scores, dim=-1, keepdim=True)


def my_blocks():
    """This rank's q, k, v blocks as leaf tensors, as if it had just computed them."""
    return [t[:, :, mine].clone().requires_grad_() for t in (q_full, k_full, v_full)]


def check(out, q, k, v):
    same = lambda a, b: torch.allclose(a, b[:, :, mine], atol=1e-5)
    show("output", same(out, out_ref), "| dq", same(q.grad, q_ref.grad), "| dk", same(k.grad, k_ref.grad), "| dv", same(v.grad, v_ref.grad))
```

- **The full `q`, `k`, `v` are only for the check.** Each rank cuts its own block of 4 tokens out of them. A real model never has the full tensors: every rank computes its block from its own tokens.
- **`attend`** is ordinary attention over one block of keys. It also returns the log-sum-exp of the scores, which the ring needs for [merging](./01-how-it-works.md#merging-the-blocks-exactly).
- **The reference** is `F.scaled_dot_product_attention(..., is_causal=True)` on the full sequence, with its gradients.

### Collectives that autograd can go through

`dist.all_gather_into_tensor` and the other collectives move numbers, but autograd does not know them, so no gradient passes. Wrapping one in a `torch.autograd.Function` fixes that. The backward of a collective is again a collective:

| Forward | Backward |
|---|---|
| all-gather: every rank gets a copy of every block | reduce-scatter: add up the gradients of all the copies, every owner keeps the sum for its block |
| ring shift: my tensor goes to rank + 1 | ring shift the other way: the gradient goes back to rank - 1 |

```python
class AllGather(torch.autograd.Function):
    """Forward: every rank gets the blocks of all ranks, joined along dim 0. Backward: reduce_scatter."""

    @staticmethod
    def forward(ctx, x):
        out = torch.empty(N * x.shape[0], *x.shape[1:], device=x.device, dtype=x.dtype)
        dist.all_gather_into_tensor(out, x.contiguous())
        return out

    @staticmethod
    def backward(ctx, grad):
        # Every rank used all blocks, so every rank has a gradient for all blocks.
        # Sum them over the ranks, and each rank keeps the slice that belongs to its own block.
        own = torch.empty(grad.shape[0] // N, *grad.shape[1:], device=grad.device, dtype=grad.dtype)
        dist.reduce_scatter_tensor(own, grad.contiguous())
        return own


class RingShift(torch.autograd.Function):
    """Forward: send my tensor to rank + 1 and receive the one of rank - 1. Backward: the other way round."""

    @staticmethod
    def shift(t, step):
        n = t.numel()
        send = [n if j == (rank + step) % N else 0 for j in range(N)]  # everything goes to one neighbour
        recv = [n if j == (rank - step) % N else 0 for j in range(N)]  # everything comes from the other one
        out = torch.empty(n, device=t.device, dtype=t.dtype)
        dist.all_to_all_single(out, t.contiguous().flatten(), output_split_sizes=recv, input_split_sizes=send)
        return out.view_as(t)

    @staticmethod
    def forward(ctx, t):
        return RingShift.shift(t, +1)

    @staticmethod
    def backward(ctx, grad):
        return RingShift.shift(grad, -1)  # the gradient travels back to the rank the block came from


def gather_kv(k, v):
    """All-gather k and v along the sequence dim, in one collective. (B, H, L, D) -> (B, H, S, D) each."""
    kv = torch.cat([k, v], dim=-1)
    kv_all = AllGather.apply(kv.movedim(2, 0)).movedim(0, 2)  # sequence dim to the front, gather, and back
    return kv_all.split(k.shape[-1], dim=-1)
```

- **`AllGather`** is the pair from the primitives page: [`all_gather`](../01-communication-primitives.md#all_gather) forward, [`reduce_scatter`](../01-communication-primitives.md#reduce_scatter) backward. [FSDP](../05-fsdp2/intro.md) uses the same pair for its weights.
- **`RingShift`** is an [`all_to_all`](../01-communication-primitives.md#all_to_all) where everything goes to one neighbour: the split sizes are zero for every other rank.

> [!WARNING]
> With collectives inside the graph, **`backward()` communicates too**. Every rank must call `loss.backward()`, and every rank's graph must contain the same collectives in the same order. Otherwise the ranks wait for each other forever.

### With an all-gather

```python
q, k, v = my_blocks()                # (B, H, L, D) each
k_all, v_all = gather_kv(k, v)       # (B, H, S, D): all keys and values, on every rank

causal = torch.ones(S, S, dtype=torch.bool, device=device).tril()[mine]  # my rows of the mask: (L, S)
out, _ = attend(q, k_all, v_all, causal)

loss = (out * w_full[:, :, mine]).sum()  # my part of the loss
loss.backward()                          # the reduce_scatter happens in here
check(out, q, k, v)
# [rank 0] output True | dq True | dk True | dv True
# [rank 1] output True | dq True | dk True | dv True
# [rank 2] output True | dq True | dk True | dv True
# [rank 3] output True | dq True | dk True | dv True
```

- Every rank holds its 4 queries and, after one collective, all 16 keys and values.
- The mask is the rank's own 4 rows of the 16 x 16 causal mask.
- `dq`, `dk`, `dv` match the reference: the gradient of each key block was collected from all four ranks by the `reduce_scatter`.

### With a ring

```python
def merge(out, lse, block_out, block_lse):
    """Combine the result so far with the result of one more key block. Exact."""
    new_lse = torch.logaddexp(lse, block_lse)
    return out * (lse - new_lse).exp() + block_out * (block_lse - new_lse).exp(), new_lse


q, k, v = my_blocks()
kv = torch.cat([k, v], dim=-1)  # the block that travels: (B, H, L, 2D)
tril = torch.ones(L, L, dtype=torch.bool, device=device).tril()

out = lse = None
for step in range(N):
    if step > 0:
        kv = RingShift.apply(kv)   # every rank passes its current block on, in every step
    owner = (rank - step) % N      # whose keys and values I hold now
    if owner > rank:
        # Keys from my future: not needed. Keep the block in the graph anyway,
        # so that this rank also takes part in the backward shift.
        out = out + 0 * kv.sum()
        continue
    block_k, block_v = kv.split(D, dim=-1)
    block_out, block_lse = attend(q, block_k, block_v, tril if step == 0 else None)
    out, lse = (block_out, block_lse) if out is None else merge(out, lse, block_out, block_lse)

loss = (out * w_full[:, :, mine]).sum()
loss.backward()                    # N - 1 shifts in the other direction happen in here
check(out, q, k, v)
# [rank 0] output True | dq True | dk True | dv True
# [rank 1] output True | dq True | dk True | dv True
# [rank 2] output True | dq True | dk True | dv True
# [rank 3] output True | dq True | dk True | dv True
```

- **Step 0** uses the rank's own block, with the causal mask inside the block.
- **Every later step** first shifts the blocks by one rank. A block from an earlier rank lies completely in the past, so it needs no mask.
- **A block from a later rank** lies completely in the future and is not used. The line `out = out + 0 * kv.sum()` looks odd, but it matters: without it this rank's graph would not contain that shift, its `backward()` would skip the matching backward shift, and the other ranks would hang waiting for it.
- **Memory.** In the forward pass a rank holds two blocks: its own and the visitor. But autograd keeps every visited block alive until `backward()`, so this simple version saves no memory in training. PyTorch's implementation has a hand-written backward that sends the blocks around the ring a second time instead of keeping them (from its source).

### A whole layer: where the weight gradient goes

Now with weights. The same projection layer sits on every rank and each rank pushes only its own tokens through it:

```python
from torch import nn

E = H * D
torch.manual_seed(1)
proj = nn.Linear(E, 3 * E).to(device)         # the layer's weights: the same on every rank
x_full = torch.randn(B, S, E, device=device)  # the layer's input


def heads(t):  # (B, T, E) -> (B, H, T, D)
    return t.view(t.shape[0], t.shape[1], H, D).transpose(1, 2)


# reference: the whole sequence on one process
q, k, v = (heads(t) for t in proj(x_full).chunk(3, dim=-1))
F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
grad_ref = proj.weight.grad.clone()
proj.zero_grad()

# context parallel: only my tokens go through the layer
q, k, v = (heads(t) for t in proj(x_full[:, mine]).chunk(3, dim=-1))
k_all, v_all = gather_kv(k, v)
causal = torch.ones(S, S, dtype=torch.bool, device=device).tril()[mine]
attend(q, k_all, v_all, causal)[0].sum().backward()

grad_mine = proj.weight.grad.clone()  # the share of the gradient that comes from my tokens
grad_sum = grad_mine.clone()
dist.all_reduce(grad_sum)             # the sum over the ranks
show("my share alone equals the full gradient:", torch.allclose(grad_mine, grad_ref, atol=1e-4),
     "| the sum over ranks does:", torch.allclose(grad_sum, grad_ref, atol=1e-4))
# [rank 0] my share alone equals the full gradient: False | the sum over ranks does: True
# [rank 1] my share alone equals the full gradient: False | the sum over ranks does: True
# [rank 2] my share alone equals the full gradient: False | the sum over ranks does: True
# [rank 3] my share alone equals the full gradient: False | the sum over ranks does: True
```

Each rank's gradient is only the share that comes from its tokens. The full gradient is the sum over the ranks. Context parallelism does not do that sum. [DDP](../03-ddp/intro.md) or [FSDP](../05-fsdp2/intro.md) over the same ranks does: see the [training step](#a-training-step) below.

---

## The PyTorch API

```python
from torch.distributed.tensor.experimental import context_parallel
```

It is a context manager and it is marked as a prototype. From reading its source in torch 2.15, entering the block does two things:

1. **It cuts the `buffers` you pass down to this rank's tokens, in place.** If load balancing applies, the tokens are first put in [head-tail order](./01-how-it-works.md#causal-attention-and-load-balancing). Leaving the block restores the buffers.
2. **It replaces `torch.nn.functional.scaled_dot_product_attention`** by a version that runs ring attention over the mesh. Leaving the block puts the original back.

Your model code stays as it is. It simply receives shorter sequences, and its attention calls communicate.

| Argument | Meaning |
|---|---|
| `mesh` | a 1D `DeviceMesh`: the ranks that share a sequence |
| `buffers` | the tensors to cut along the sequence: input tokens, labels, position ids, anything with a sequence dim. No `nn.Parameter` |
| `buffer_seq_dims` | for each buffer, which of its dims is the sequence |
| `no_restore_buffers` | buffers that need not be restored after the block (saves a copy) |

### One attention call

```python
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import context_parallel_unshard

mesh = init_device_mesh(device, (world_size,))
B, H, S, D = 2, 2, 256, 8

torch.manual_seed(0)
q, k, v = (torch.randn(B, H, S, D, device=device) for _ in range(3))  # the full sequence, the same on every rank
positions = torch.arange(S, device=device)
reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # what one GPU computes

with context_parallel(mesh, buffers=[q, k, v, positions], buffer_seq_dims=[2, 2, 2, 0]):
    # Inside the block every buffer is cut down, in place, to this rank's tokens.
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # patched: this is ring attention now
    held = f"{positions[0].item()}-{positions[31].item()} and {positions[32].item()}-{positions[63].item()}"
    show("q", tuple(q.shape), "| out", tuple(out.shape), "| I hold positions", held)
    (full,) = context_parallel_unshard(mesh, [out], [2])           # all-gather the outputs, undo the reordering

show("after the block: q", tuple(q.shape), "| equal to one GPU:", torch.allclose(full, reference, atol=1e-5))
# [rank 0] q (2, 2, 64, 8) | out (2, 2, 64, 8) | I hold positions 0-31 and 224-255
# [rank 0] after the block: q (2, 2, 256, 8) | equal to one GPU: True
# [rank 1] q (2, 2, 64, 8) | out (2, 2, 64, 8) | I hold positions 32-63 and 192-223
# [rank 1] after the block: q (2, 2, 256, 8) | equal to one GPU: True
# [rank 2] q (2, 2, 64, 8) | out (2, 2, 64, 8) | I hold positions 64-95 and 160-191
# [rank 2] after the block: q (2, 2, 256, 8) | equal to one GPU: True
# [rank 3] q (2, 2, 64, 8) | out (2, 2, 64, 8) | I hold positions 96-127 and 128-159
# [rank 3] after the block: q (2, 2, 256, 8) | equal to one GPU: True
```

- Inside the block `q` is 64 tokens long, not 256, and so is the output.
- **The tokens are not contiguous.** Rank 0 holds positions 0-31 and 224-255: the head-tail order.
- `context_parallel_unshard` gathers the per-rank outputs and puts the tokens back in their original order. It is imported from the private module `torch.distributed.tensor.experimental._attention`.

### A training step

A small language model, trained for one step on one GPU, and then with context parallelism for the sequence and [DDP](../03-ddp/intro.md) for the weights:

```python
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.nn.parallel import DistributedDataParallel

mesh = init_device_mesh(device, (world_size,))
B, S, V, E, H = 2, 256, 50, 32, 2  # batch, sequence length, vocabulary, hidden size, heads


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, E), nn.Embedding(S, E)
        self.norm1, self.norm2 = nn.LayerNorm(E), nn.LayerNorm(E)
        self.qkv, self.proj = nn.Linear(E, 3 * E), nn.Linear(E, E)
        self.mlp = nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(), nn.Linear(4 * E, E))
        self.head = nn.Linear(E, V)

    def forward(self, tokens, positions):
        x = self.tok(tokens) + self.pos(positions)  # per token
        b, t, _ = x.shape
        q, k, v = (z.view(b, t, H, -1).transpose(1, 2) for z in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # the only place where tokens meet
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, E))
        x = x + self.mlp(self.norm2(x))             # per token
        return self.head(x)


torch.manual_seed(0)
model = TinyLM().to(device)                          # the same weights on every rank
tokens = torch.randint(0, V, (B, S), device=device)  # the same batch on every rank
labels = torch.randint(0, V, (B, S), device=device)
positions = torch.arange(S, device=device)


def loss_of(net, tokens, labels, positions):
    return F.cross_entropy(net(tokens, positions).flatten(0, 1), labels.flatten())  # the mean over the tokens given


# one GPU, the whole sequence
loss_ref = loss_of(model, tokens, labels, positions)
loss_ref.backward()
grad_ref = model.qkv.weight.grad.clone()
model.zero_grad()

# context parallel for the sequence, DDP for the weights
ddp_model = DistributedDataParallel(model)
with context_parallel(mesh, buffers=[tokens, labels, positions], buffer_seq_dims=[1, 1, 0]):
    show("inside: tokens", tuple(tokens.shape), "labels", tuple(labels.shape), "positions", tuple(positions.shape))
    loss = loss_of(ddp_model, tokens, labels, positions)  # the mean over MY quarter of the tokens
    loss.backward()  # the ring attention backward, and DDP averages the weight gradients over the ranks

mean_loss = loss.detach().clone()
dist.all_reduce(mean_loss)
mean_loss /= world_size
grad = model.qkv.weight.grad
show(f"my loss {loss.item():.4f} | mean over the ranks {mean_loss.item():.4f} | one GPU {loss_ref.item():.4f}",
     "| gradient equals one GPU:", torch.allclose(grad, grad_ref, rtol=1e-4, atol=1e-8),
     f"(max diff {(grad - grad_ref).abs().max().item():.1e}, largest entry {grad_ref.abs().max().item():.1e})")
# [rank 0] inside: tokens (2, 64) labels (2, 64) positions (64,)
# [rank 0] my loss 4.2945 | mean over the ranks 4.2782 | one GPU 4.2782 | gradient equals one GPU: True (max diff 6.5e-10, largest entry 2.2e-03)
# [rank 1] inside: tokens (2, 64) labels (2, 64) positions (64,)
# [rank 1] my loss 4.2418 | mean over the ranks 4.2782 | one GPU 4.2782 | gradient equals one GPU: True (max diff 6.5e-10, largest entry 2.2e-03)
# [rank 2] inside: tokens (2, 64) labels (2, 64) positions (64,)
# [rank 2] my loss 4.3117 | mean over the ranks 4.2782 | one GPU 4.2782 | gradient equals one GPU: True (max diff 6.5e-10, largest entry 2.2e-03)
# [rank 3] inside: tokens (2, 64) labels (2, 64) positions (64,)
# [rank 3] my loss 4.2648 | mean over the ranks 4.2782 | one GPU 4.2782 | gradient equals one GPU: True (max diff 6.5e-10, largest entry 2.2e-03)
```

- **Pass everything that has a sequence dim as a buffer**: the tokens, the labels and the position ids. Note `buffer_seq_dims=[1, 1, 0]`: the position ids have no batch dim.
- **CP splits the sequence, DDP syncs the weights.** Each rank computes the loss over its quarter of the tokens, and a gradient from those tokens only. DDP averages the gradients over the ranks. Every rank holds the same number of tokens, so the average of the four per-rank means is exactly the mean over all tokens: the gradient is the one-GPU gradient.
- **The loss to log is the mean over the ranks**, not the value on one rank.
- **`loss.backward()` is inside the block.** See [Gotchas](./03-gotchas-and-practice.md#gotchas).
- [FSDP](../05-fsdp2/intro.md) in place of DDP does the same for the gradients and also shards the weights (not run here).

### Choosing how the blocks travel

```python
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options, context_parallel_unshard, set_rotate_method

mesh = init_device_mesh(device, (world_size,))
torch.manual_seed(0)
q, k, v = (torch.randn(2, 2, 256, 8, device=device) for _ in range(3))


def run(is_causal):
    with context_parallel(mesh, buffers=[q, k, v], buffer_seq_dims=[2, 2, 2]):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        (full,) = context_parallel_unshard(mesh, [out], [2])
    return torch.allclose(full, F.scaled_dot_product_attention(q, k, v, is_causal=is_causal), atol=1e-5)


for method in ("allgather", "alltoall"):  # how the key/value blocks reach the other ranks
    set_rotate_method(method)
    ok = run(is_causal=True)
    if rank == 0:
        show(f"rotate method {method}: equal to one GPU:", ok)
set_rotate_method("allgather")            # the default

try:
    run(is_causal=False)
except RuntimeError as e:
    if rank == 0:
        show("not causal:", e)

_cp_options.enable_load_balance = False   # a private switch: there is no public one
ok = run(is_causal=False)
if rank == 0:
    show("not causal, load balancing off: equal to one GPU:", ok)
_cp_options.enable_load_balance = True
# [rank 0] rotate method allgather: equal to one GPU: True
# [rank 0] rotate method alltoall: equal to one GPU: True
# [rank 0] not causal: Load balancing requires `is_causal=True`.
# [rank 0] not causal, load balancing off: equal to one GPU: True
```

| Rotate method | What happens | Trade-off |
|---|---|---|
| `"allgather"` (default) | one all-gather of all key/value blocks, then each step picks its block | one collective, all keys and values in memory |
| `"alltoall"` | the blocks are shifted to the next rank step by step | N - 1 collectives, one visiting block in memory |

- `set_rotate_method` is global: it applies to every later attention call.
- **Non-causal attention raises** with the default settings, because load balancing is on and only knows causal masks. The switch to turn it off, `_cp_options.enable_load_balance`, is private.

### Summary

| Name | Where | What |
|---|---|---|
| `context_parallel(mesh, buffers=..., buffer_seq_dims=..., no_restore_buffers=...)` | `torch.distributed.tensor.experimental` | the context manager |
| `context_parallel_unshard(mesh, buffers, seq_dims)` | `..._attention` (private) | all-gather per-rank tensors along the sequence, undo the reordering |
| `set_rotate_method("allgather" or "alltoall")` | `..._attention` (private) | how key/value blocks travel |
| `_cp_options.enable_load_balance` | `..._attention` (private) | head-tail reordering on / off, default on |
| `_cp_options.convert_to_f32` | `..._attention` (private) | merge the block results in float32, default on |
