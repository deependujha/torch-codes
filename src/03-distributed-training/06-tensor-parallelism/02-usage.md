# Usage

Tensor parallelism in PyTorch is one function and a plan. You say **which layers are cut which way**, and `parallelize_module` turns their weights into [DTensors](../02-device-mesh-and-dtensor.md#dtensor) and adds the communication.

```python
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

plan = {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}
model = parallelize_module(model, mesh, plan)
```

The idea behind it is on the previous page, [How It Works](./01-how-it-works.md). Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## Setup for these pages

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. The snippets of the tensor parallelism and sequence parallelism pages also use this small transformer. Put it after the setup:

```python
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        # (B, T, heads * head_dim) -> (B, heads, T, head_dim). The -1 is the number of heads on THIS rank.
        q = self.wq(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, vocab=64, dim=32, n_heads=4, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))
```

- **Named layers.** The plan refers to layers by name (`attn.wq`, `mlp.fc1`), so every layer that will be cut is its own attribute.
- **`view(B, T, -1, self.head_dim)`**, not `view(B, T, n_heads, -1)`. Under TP a rank holds only some of the heads. Fix the size of a head and let the number of heads be worked out. More [below](#shape-code-between-the-two-layers).

Two more pieces are used by several snippets. The plan for this model:

```python
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

TP_PLAN = {
    "blocks.*.attn.wq": ColwiseParallel(),
    "blocks.*.attn.wk": ColwiseParallel(),
    "blocks.*.attn.wv": ColwiseParallel(),
    "blocks.*.attn.wo": RowwiseParallel(),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(),
}
```

And a helper that records which collectives DTensor runs. It wraps functions of a private module, so use it to look and learn, not in real code:

```python
import torch.distributed._functional_collectives as funcol

calls = []  # the collectives DTensor ran since the last calls.clear()


def _record(name):
    original = getattr(funcol, name)

    def wrapper(*args, **kwargs):
        calls.append(name.replace("_single", ""))
        return original(*args, **kwargs)

    setattr(funcol, name, wrapper)


for _name in ("all_reduce", "all_gather_single", "reduce_scatter_single", "all_to_all_single"):
    _record(_name)
```

---

## Three steps

```python
import copy
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))

torch.manual_seed(0)  # the same seed on every rank: same weights, same input
mlp = MLP(dim=8).to(device)
x = torch.randn(2, 5, 8, device=device)
expected = mlp(x)     # the plain, single-device result

tp_mlp = parallelize_module(copy.deepcopy(mlp), mesh, {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()})

calls.clear()
out = tp_mlp(x)       # a normal call, plain tensors in and out
if rank == 0:
    for name, p in tp_mlp.named_parameters():
        show(f"{name:10s} {str(p.placements):18s} on this rank {tuple(p.to_local().shape)} of {tuple(p.shape)}")
show("same as single device:", torch.allclose(out, expected, atol=1e-6), "| forward ran:", calls)
# [rank 0] fc1.weight (Shard(dim=0),)    on this rank (8, 8) of (32, 8)
# [rank 0] fc1.bias   (Shard(dim=0),)    on this rank (8,) of (32,)
# [rank 0] fc2.weight (Shard(dim=1),)    on this rank (8, 8) of (8, 32)
# [rank 0] fc2.bias   (Replicate(),)     on this rank (8,) of (8,)
# [rank 0] same as single device: True | forward ran: ['all_reduce']
# [rank 1] same as single device: True | forward ran: ['all_reduce']
# [rank 2] same as single device: True | forward ran: ['all_reduce']
# [rank 3] same as single device: True | forward ran: ['all_reduce']
```

1. **A mesh.** `parallelize_module` takes a 1D [mesh](../02-device-mesh-and-dtensor.md#devicemesh): the ranks that share each layer.
2. **A plan.** Here `fc1` is cut by output and `fc2` by input, the pair from the previous page.
3. **`parallelize_module`.** It replaces the parameters of the named layers by DTensors and adds hooks that convert inputs and outputs.

After that the model is called like before. Plain tensors go in and come out, and the result equals the single-device one.

What happened to the parameters:

| Parameter | Placement | Meaning |
|---|---|---|
| `fc1.weight`, `fc1.bias` | `Shard(0)` | each rank has the weights and biases of its 8 of the 32 hidden units |
| `fc2.weight` | `Shard(1)` | each rank has the columns that read its 8 hidden units |
| `fc2.bias` | `Replicate()` | a bias of the **output**, which is not cut. It is added once, not once per rank |

The values come from rank 0: `parallelize_module` sends rank 0's weights to the others (`src_data_rank=0`), so that the result is the model rank 0 started with.

---

## The styles

Everything in `torch.distributed.tensor.parallel`, with the defaults read from the 2.15 source. All arguments are keyword-only.

| Style | Works on | Parameters become | Input it needs | Output it gives |
|---|---|---|---|---|
| `ColwiseParallel()` | `nn.Linear` | weight and bias `Shard(0)` | `Replicate` | `Shard(-1)` |
| | `nn.Embedding` | weight `Shard(1)` (the embedding dim) | `Replicate` | `Shard(-1)` |
| `RowwiseParallel()` | `nn.Linear` | weight `Shard(1)`, bias `Replicate` | `Shard(-1)` | `Partial`, turned into `Replicate` |
| | `nn.Embedding` | weight `Shard(0)` (the vocabulary) | `Replicate` | `Partial`, turned into `Replicate` |
| `SequenceParallel()` | `nn.LayerNorm`, `nn.Dropout`, RMSNorm | `Replicate` | `Shard(1)` (the sequence dim) | `Shard(1)` |
| `PrepareModuleInput(...)` | any module | unchanged | converts the inputs | |
| `PrepareModuleOutput(...)` | any module | unchanged | | converts the outputs |
| `PrepareModuleInputOutput(...)` | any module | unchanged | both of the above | |

`SequenceParallel` belongs to [sequence parallelism](../07-sequence-parallelism/intro.md).

### Arguments of `ColwiseParallel` and `RowwiseParallel`

| Argument | Default (column-wise / row-wise) | Meaning |
|---|---|---|
| `input_layouts` | `Replicate()` / `Shard(-1)` | What the incoming plain tensor **is**. Nothing checks it. If it differs from what the layer needs, the input is redistributed first |
| `output_layouts` | `Shard(-1)` / `Replicate()` | What you want out. If it differs from what the layer naturally gives, the output is redistributed |
| `use_local_output` | `True` | `True`: return a plain tensor (this rank's part). `False`: return the DTensor |

The layouts are how communication is chosen. You never call a collective. You state a layout, and the [`redistribute`](../02-device-mesh-and-dtensor.md#redistribute) between "what it is" and "what is needed" picks one:

| From | To | Collective |
|---|---|---|
| `Partial` | `Replicate` | `all_reduce` |
| `Partial` | `Shard(1)` | `reduce_scatter` |
| `Shard(1)` or `Shard(-1)` | `Replicate` | `all_gather` |
| `Replicate` | `Shard(-1)` | none, each rank keeps its slice |

### Arguments of the `PrepareModule...` styles

They cut no weights. They only convert what goes into or comes out of a module, with a forward pre-hook and a forward hook.

| Argument | Meaning |
|---|---|
| `input_layouts` | One placement per positional input: what each incoming tensor is. `None` for inputs that are not tensors or should be left alone |
| `desired_input_layouts` | What each input should be turned into. Same length as `input_layouts` |
| `input_kwarg_layouts`, `desired_input_kwarg_layouts` | The same for keyword inputs, as dicts |
| `output_layouts`, `desired_output_layouts` | The same for outputs (`PrepareModuleOutput`, `PrepareModuleInputOutput`) |
| `use_local_output` | Hand on plain tensors or DTensors. Default `False` for inputs, `True` for outputs |

### The plan

A dict from module path to style.

- Paths are relative to the module passed in: `"mlp.fc1"`.
- Each part of a path may use wildcards (`*`, `?`, `[...]`): `"blocks.*.mlp.fc1"` covers the `fc1` of every block.
- `""` means the module itself.
- A single style instead of a dict applies it to the module itself.
- **A path that matches nothing only gives a warning.** See [Gotchas](./03-combining-and-gotchas.md#gotchas).

---

## A whole transformer

Six lines of plan cover every block. The snippet checks loss and every gradient against the plain model on one device, and counts the collectives.

```python
import copy
from collections import Counter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))

torch.manual_seed(0)
model = Transformer(vocab=64, dim=32, n_heads=4, n_layers=2).to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)
targets = torch.randint(0, 64, (2, 8), device=device)

# reference: the plain model on one device
ref_loss = F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten())
ref_loss.backward()
ref_grads = {name: p.grad.clone() for name, p in model.named_parameters()}
model.zero_grad()

plan = {
    "blocks.*.attn.wq": ColwiseParallel(),
    "blocks.*.attn.wk": ColwiseParallel(),
    "blocks.*.attn.wv": ColwiseParallel(),
    "blocks.*.attn.wo": RowwiseParallel(),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(),
}
tp_model = parallelize_module(copy.deepcopy(model), mesh, plan)
# after parallelize_module. foreach=False: the model now has DTensor and plain parameters (see Gotchas)
optimizer = torch.optim.AdamW(tp_model.parameters(), lr=1e-3, foreach=False)

calls.clear()
loss = F.cross_entropy(tp_model(tokens).flatten(0, 1), targets.flatten())
forward_calls = dict(Counter(calls))
calls.clear()
loss.backward()
backward_calls = dict(Counter(calls))

wrong = []
for name, p in tp_model.named_parameters():
    grad = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
    if not torch.allclose(grad, ref_grads[name], atol=1e-5):
        wrong.append(name)
optimizer.step()

if rank == 0:
    show(f"loss {loss.item():.5f} (single device {ref_loss.item():.5f}) | gradients that differ: {wrong}")
    show("forward:", forward_calls, "| backward:", backward_calls)
# [rank 0] loss 4.30393 (single device 4.30393) | gradients that differ: []
# [rank 0] forward: {'all_reduce': 4} | backward: {'all_reduce': 8}
```

- **Loss and gradients are the same** as on a single device. TP changes where the computation happens, not its result.
- **Forward: 4 `all_reduce`**. 2 blocks, 2 pairs each, as predicted.
- **Backward: 8 `all_reduce`**. One per column-wise layer: `wq`, `wk`, `wv` and `fc1`, in 2 blocks.
- **The optimizer is created after `parallelize_module`**, because the parameters are new objects.

### One `all_reduce` instead of three

`wq`, `wk` and `wv` read the same input, but each of them wraps it into a DTensor by itself. In backward that gives three shares of the same gradient and three `all_reduce`s. Wrap the input once, at the door of the attention module, and the three layers share one DTensor:

```python
from collections import Counter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel, PrepareModuleInput, RowwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer().to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)

plan = {
    # turn the input of the whole attention module into ONE replicated DTensor, shared by wq, wk and wv
    "blocks.*.attn": PrepareModuleInput(input_layouts=(Replicate(),), desired_input_layouts=(Replicate(),)),
    "blocks.*.attn.wq": ColwiseParallel(),
    "blocks.*.attn.wk": ColwiseParallel(),
    "blocks.*.attn.wv": ColwiseParallel(),
    "blocks.*.attn.wo": RowwiseParallel(),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(),
}
tp_model = parallelize_module(model, mesh, plan)

loss = tp_model(tokens).sum()
calls.clear()
loss.backward()
if rank == 0:
    show("backward:", dict(Counter(calls)))
# [rank 0] backward: {'all_reduce': 4}
```

8 became 4: one per pair, in both directions. The forward result is unchanged.

---

## Shape code between the two layers

After a column-wise layer a rank holds a slice of the features. Code between the two layers that reshapes by features has to cope with that. In attention it is the split into heads.

There are two ways.

**Plain tensors, and shape code that does not assume the full size.** This is what the model on this page does: `view(B, T, -1, self.head_dim)`. It runs on any device and any backend, and it is the default (`use_local_output=True`).

**Keep q, k and v as DTensors.** A DTensor knows the global shape, so unchanged model code like `view(B, T, n_heads, head_dim)` works. The price is that every operation up to the row-wise layer must be one DTensor knows how to run sharded:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer().to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)
expected = model(tokens)

plan = {
    "blocks.*.attn.wq": ColwiseParallel(use_local_output=False),  # q, k, v stay DTensors,
    "blocks.*.attn.wk": ColwiseParallel(use_local_output=False),  # so the view and the attention
    "blocks.*.attn.wv": ColwiseParallel(use_local_output=False),  # see the global shape
    "blocks.*.attn.wo": RowwiseParallel(),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(),
}
tp_model = parallelize_module(model, mesh, plan)
try:
    out = tp_model(tokens)
    show("same as single device:", torch.allclose(out, expected, atol=1e-5))
except NotImplementedError as e:
    show("NotImplementedError:", e)
# [rank 0] same as single device: True
# [rank 1] same as single device: True
# [rank 2] same as single device: True
# [rank 3] same as single device: True
```

> [!WARNING]
> This runs on CUDA. On CPU the same snippet stops in `F.scaled_dot_product_attention` with `NotImplementedError: Operator aten._scaled_dot_product_flash_attention_for_cpu.default does not have a sharding strategy registered.` (checked with 4 CPU processes).

---

## Embedding, output head and the loss

The embedding table and the output projection are often the largest matrices of a small model. Both can go in the plan.

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, loss_parallel, parallelize_module

mesh = init_device_mesh(device, (4,))
torch.manual_seed(0)
model = Transformer(vocab=64, dim=32).to(device)
tokens = torch.randint(0, 64, (2, 8), device=device)
targets = torch.randint(0, 64, (2, 8), device=device)
expected = F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten())

plan = {
    "embed": RowwiseParallel(input_layouts=Replicate()),  # the vocabulary rows are split. Token ids come in replicated
    "blocks.*.attn.wq": ColwiseParallel(),
    "blocks.*.attn.wk": ColwiseParallel(),
    "blocks.*.attn.wv": ColwiseParallel(),
    "blocks.*.attn.wo": RowwiseParallel(),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(),
    "head": ColwiseParallel(use_local_output=False),      # keep the logits as a DTensor, sharded on the vocabulary
}
tp_model = parallelize_module(model, mesh, plan)

logits = tp_model(tokens)
with loss_parallel():  # the backward call must be inside too
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()

if rank == 0:
    show("embed.weight on this rank", tuple(tp_model.embed.weight.to_local().shape), "of", tuple(tp_model.embed.weight.shape))
    show("logits", logits.placements, "on this rank", tuple(logits.to_local().shape), "of", tuple(logits.shape))
    show(f"loss {loss.item():.5f} | single device {expected.item():.5f}")
# [rank 0] embed.weight on this rank (16, 32) of (64, 32)
# [rank 0] logits (Shard(dim=2),) on this rank (2, 8, 16) of (2, 8, 64)
# [rank 0] loss 4.30393 | single device 4.30393
```

- **`embed`: row-wise.** The table is cut along the vocabulary, 16 of 64 rows per rank. A token id is found on exactly one rank, the others contribute zeros, and an `all_reduce` puts the lookups together. `input_layouts=Replicate()` because token ids arrive whole on every rank.
- **`head`: column-wise.** Each rank computes the logits for its 16 vocabulary entries.
- **`loss_parallel()`** computes cross-entropy directly on logits that are cut along the class dim, without first gathering the full `(batch, sequence, vocabulary)` tensor on every rank. The logits must stay a DTensor for that, so `use_local_output=False`. `backward()` has to be called inside the `with` block too.

Without `loss_parallel`, give the head `output_layouts=Replicate()`. Then the logits are gathered, and the loss is computed as usual.

---

## A training loop

```python
import copy
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

mesh = init_device_mesh(device, (4,))

torch.manual_seed(0)  # 1. the same seed on every TP rank
model = Transformer(vocab=64, dim=32, n_heads=4, n_layers=2).to(device)
single = copy.deepcopy(model)  # a plain copy, trained next to it for comparison

plan = {
    "blocks.*.attn.wq": ColwiseParallel(),
    "blocks.*.attn.wk": ColwiseParallel(),
    "blocks.*.attn.wv": ColwiseParallel(),
    "blocks.*.attn.wo": RowwiseParallel(),
    "blocks.*.mlp.fc1": ColwiseParallel(),
    "blocks.*.mlp.fc2": RowwiseParallel(),
}
model = parallelize_module(model, mesh, plan)                 # 2. parallelize
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, foreach=False)   # 3. then build the optimizer
single_optimizer = torch.optim.AdamW(single.parameters(), lr=3e-3)

data = torch.randint(0, 64, (16, 9), device=device)  # every TP rank sees the SAME batch
tokens, targets = data[:, :-1], data[:, 1:]

for step in range(30):
    for net, opt in ((model, optimizer), (single, single_optimizer)):
        opt.zero_grad()
        loss = F.cross_entropy(net(tokens).flatten(0, 1), targets.flatten())
        loss.backward()
        opt.step()
        if net is model:
            tp_loss = loss.item()
    if rank == 0 and step in (0, 14, 29):
        show(f"step {step:2d}  tensor parallel {tp_loss:.4f}  single device {loss.item():.4f}")
# [rank 0] step  0  tensor parallel 4.4693  single device 4.4693
# [rank 0] step 14  tensor parallel 2.6496  single device 2.6496
# [rank 0] step 29  tensor parallel 1.2394  single device 1.2394
```

The checklist, in order:

1. **Same seed on every TP rank**, before the model is built. Layers that are not in the plan must start identical.
2. **`parallelize_module`.**
3. **Then the optimizer**, with `foreach=False` if some parameters are still plain tensors. The reason is in [Gotchas](./03-combining-and-gotchas.md#gotchas).
4. **The same batch on every TP rank.** This is the opposite of data parallel.

The loss follows the single-device run exactly for all 30 steps.

---

## Saving and loading

`state_dict()` of a parallelized model holds DTensors for the layers in the plan. For a normal checkpoint, turn them into full tensors first:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

mesh = init_device_mesh(device, (4,))
torch.manual_seed(1)
tp_model = parallelize_module(Transformer().to(device), mesh, TP_PLAN)
tokens = torch.randint(0, 64, (2, 8), device=device)

# DTensor -> full tensor. full_tensor() is a collective, so every rank runs this line
state = {k: (v.full_tensor() if isinstance(v, DTensor) else v) for k, v in tp_model.state_dict().items()}
if rank == 0:
    torch.save(state, "tp_model.pt")   # a normal checkpoint, written once

torch.manual_seed(2)
plain = Transformer().to(device)       # a plain model with other weights
plain.load_state_dict(state)
same = torch.allclose(plain(tokens), tp_model(tokens), atol=1e-5)   # tp_model(...) communicates: every rank calls it
kinds = sorted({type(v).__name__ for v in tp_model.state_dict().values()})
if rank == 0:
    show("state_dict of the TP model holds:", kinds, "| the plain model gives the same output:", same)
# [rank 0] state_dict of the TP model holds: ['DTensor', 'Tensor'] | the plain model gives the same output: True
```

- `full_tensor()` gathers the whole weight onto every rank. That is fine for a model that fits on one GPU. For a model that does not, save the DTensors with `torch.distributed.checkpoint`, described with [FSDP2](../05-fsdp2/intro.md).
- **To load a normal checkpoint**, call `load_state_dict` on the plain model first, and `parallelize_module` after.

Next: [Combining & Gotchas](./03-combining-and-gotchas.md).
