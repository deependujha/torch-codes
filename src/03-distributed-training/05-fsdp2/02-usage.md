# Usage

Three steps: build the model as usual, call `fully_shard` on each block and then on the root, and create the optimizer afterwards. The training loop does not change.

```python
for block in model.blocks:
    fully_shard(block, mesh=mesh)
fully_shard(model, mesh=mesh)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## Setup for these pages

A small model with blocks, a batch that is different on every rank, a 1D mesh, and a helper that builds the sharded model. The snippets on this page, the [checkpointing page](./03-checkpointing.md) and the [tuning page](./04-tuning-and-gotchas.md) continue from it.

```python
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class Net(nn.Module):
    def __init__(self, dim=64, depth=4):
        super().__init__()
        self.embed = nn.Linear(20, dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.head = nn.Linear(dim, 4)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def make_batch(step, r=rank, batch_size=32):
    """The batch of rank r at a given step: different on every rank and step, the same on every run."""
    g = torch.Generator().manual_seed(1000 * step + r)
    x = torch.randn(batch_size, 20, generator=g)
    y = (x[:, 0] > 0).long() * 2 + (x[:, 1] > 0).long()  # 4 classes
    return x.to(device), y.to(device)


mesh = init_device_mesh(device, (world_size,))  # a 1D mesh: every parameter is shared by all ranks


def sharded_net(seed=0, mesh=mesh, **fsdp_kwargs):
    """A fresh Net with FSDP applied: each block is one group, the root takes what is left (embed, head)."""
    torch.manual_seed(seed)  # the same initial weights on every rank
    model = Net().to(device)
    for block in model.blocks:
        fully_shard(block, mesh=mesh, **fsdp_kwargs)
    fully_shard(model, mesh=mesh, **fsdp_kwargs)
    return model
```

- **`torch.manual_seed(0)` on every rank.** Each rank keeps its slice of the weights *it* initialized. With the same seed everywhere, the slices fit together into exactly the weights one process would have created.
- **`.to(device)` before `fully_shard`** is the simple way. `fully_shard` also moves the parameters to the mesh's device itself.

---

## Apply it

```python
torch.manual_seed(0)  # the same initial weights on every rank
model = Net().to(device)

for block in model.blocks:     # 1. every block becomes its own group
    fully_shard(block, mesh=mesh)
fully_shard(model, mesh=mesh)  # 2. the root last: it takes the parameters no group has yet (embed, head)

w = model.blocks[0].fc1.weight  # was a plain (256, 64) parameter
if rank == 0:
    show("model:", type(model).__name__, "| block:", type(model.blocks[0]).__name__,
         "| is FSDPModule:", isinstance(model, FSDPModule), "| still a Net:", isinstance(model, Net))
    show("fc1.weight:", type(w).__name__, w.placements, "| shape", tuple(w.shape))
show("my shard of fc1.weight:", tuple(w.to_local().shape), "| of head.weight:", tuple(model.head.weight.to_local().shape))
# [rank 0] model: FSDPNet | block: FSDPBlock | is FSDPModule: True | still a Net: True
# [rank 0] fc1.weight: DTensor (Shard(dim=0),) | shape (256, 64)
# [rank 0] my shard of fc1.weight: (64, 64) | of head.weight: (1, 64)
# [rank 1] my shard of fc1.weight: (64, 64) | of head.weight: (1, 64)
# [rank 2] my shard of fc1.weight: (64, 64) | of head.weight: (1, 64)
# [rank 3] my shard of fc1.weight: (64, 64) | of head.weight: (1, 64)
```

- **`fully_shard` changes the module in place** and also returns it. The class becomes `FSDPNet`: a subclass of `FSDPModule` and of your `Net`, so `isinstance(model, Net)` still holds and your own methods still exist.
- **Every parameter is now a `DTensor`** with `Shard(0)`. `.shape` is the shape of the whole weight. `.to_local()` is this rank's piece.
- **The order of the calls matters.** A call takes every parameter of the module that is not in a group yet. Blocks first, root last. See [Groups](./01-how-it-works.md#groups).
- **`Net().to(device)` puts the whole model on the GPU before it is sharded.** Fine here. For a model that is too big for that, see [the next section](#a-model-that-does-not-fit-on-one-gpu).

The arguments of `fully_shard`:

| Argument | Default | Meaning |
|---|---|---|
| `module` | | The module to turn into one group. A list of modules makes one group out of all of them. |
| `mesh` | a 1D mesh over all ranks | Where to shard. 1D: plain FSDP. 2D: [HSDP](./04-tuning-and-gotchas.md#hsdp-replicate-and-shard) (hybrid sharded data parallel). |
| `reshard_after_forward` | `None`: `True`, but `False` for the root | Free the full weights after forward (and gather again in backward), or keep them. See [tuning](./04-tuning-and-gotchas.md#reshard_after_forward). |
| `mp_policy` | no casting | [Mixed precision](#mixed-precision). |
| `offload_policy` | none | `CPUOffloadPolicy()` keeps the shards, gradients and optimizer state in CPU memory. See [CPU offload](./04-tuning-and-gotchas.md#cpu-offload-offload_policy). |
| `shard_placement_fn` | `None` | Shard a parameter on another dim than 0. See [other arguments](./04-tuning-and-gotchas.md#other-arguments). |
| `ignored_params` | `None` | Parameters FSDP should leave alone. |
| `dp_mesh_dims` | `None` | For a model whose parameters are already DTensors on a larger mesh (tensor parallelism plus FSDP). |

---

## A model that does not fit on one GPU

`Net().to(device)` and then `fully_shard`, as above, puts the **whole** model on every GPU before it is sharded. A model that only fits once it is sharded runs out of memory right there.

So never create the full weights. Build the model on the **`meta` device** (shapes only, no memory), shard that, then allocate:

```python
with torch.device("meta"):     # 1. build: parameters have a shape and a dtype, but no memory
    model = Net()

for block in model.blocks:     # 2. shard: fully_shard only needs the shapes
    fully_shard(block, mesh=mesh)
fully_shard(model, mesh=mesh)

model.to_empty(device=device)  # 3. allocate: only this rank's shards, on its GPU. The values are garbage

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

Then fill the weights, in one of three ways.

**From a DCP checkpoint** (resuming):

```python
dcp.load({"app": AppState(model, optimizer)}, checkpoint_id="checkpoint/step_5")
```

**From a normal `torch.save` file** (pretrained weights). Only rank 0 reads the file:

```python
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

full = torch.load("model_full.pt")["app"]["model"] if rank == 0 else {}
set_model_state_dict(model, full, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
```

**From scratch** (random init, on GPUs only, see the warning):

```python
torch.manual_seed(0)           # the same seed on every rank
for module in model.modules():
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()
```

- **`to_empty(device)`, not `to(device)`.** A meta tensor has no values to move. `to_empty` allocates memory of the right size, here only the shard, and leaves it uninitialised. So the fill step is not optional.
- **Nothing is ever full.** A rank holds 0 numbers after steps 1 and 2 and a quarter of the model after step 3 (33,617 of 134,468). With `Net().to(device)` it holds all 134,468 first.
- **[`dcp.load`](./03-checkpointing.md#save-and-load-with-dcp)** reads each rank's shards straight from the checkpoint.
- **`broadcast_from_rank0=True`**: rank 0 holds the full state dict in CPU memory and sends it out tensor by tensor. The other ranks pass an empty dict. The file here is the one from the [converter](./03-checkpointing.md#from-a-dcp-checkpoint-the-converter), which is why the weights are under `["app"]["model"]`.
- **`nn.Module` has no recursive `reset_parameters()`**, so loop over `model.modules()`, or call your model's own init function.
- **The optimizer goes after `fully_shard`**, as always. After `to_empty` is the usual place.

The two loads gave the fingerprint of the model that was saved. The random init gave every rank a different part of one random tensor, with the spread of a normal init (std 0.0719 against 0.0720). The numbers themselves are not the ones a single process would draw from the same seed.

What it saves, measured while building a 403M-parameter model (1.50 GiB of weights) on 4 T4s:

| How the model is built | GPU peak | GPU after | CPU memory peak, per process |
|---|---|---|---|
| `Net().to(device)`, then `fully_shard` | 1.53 GiB | 0.38 GiB | 2.31 GiB |
| `Net()` on CPU, then `fully_shard` | 0.50 GiB | 0.38 GiB | 2.31 GiB |
| `meta`, `fully_shard`, `to_empty`, init | 0.38 GiB | 0.38 GiB | 0.96 GiB |

- **All three end the same**: 0.38 GiB, a quarter of the model. They differ in the peak on the way.
- **`Net().to(device)` first** needs the whole model on every GPU: 1.53 GiB.
- **Building on CPU** (`Net()`, no `.to(device)`) is the halfway option: `fully_shard` moves one group at a time to the GPU and shards it, so the GPU peak is the shards plus one block. The normal init just works. The price is the full model in CPU memory in every process.
- **`meta`** never holds the full model anywhere.

> [!WARNING]
> **The random init needs a GPU mesh and the same seed on every rank.** DTensor's random ops are only correct on CUDA. On a CPU mesh (`gloo`) every rank draws the same numbers, and each weight comes out as four identical quarters.

---

## What happens to a parameter during a step

```python
model = sharded_net()
block = model.blocks[0]


def kind(p):
    return f"DTensor, local {tuple(p.to_local().shape)}" if isinstance(p, DTensor) else f"Tensor {tuple(p.shape)}"


seen = {}
hook = block.fc1.register_forward_hook(lambda module, args, out: seen.update(inside=kind(module.weight)))

x, y = make_batch(0)
before = kind(block.fc1.weight)
loss = F.cross_entropy(model(x), y)
after_forward = kind(block.fc1.weight), kind(model.head.weight)
loss.backward()
after_backward = kind(block.fc1.weight), kind(model.head.weight)
hook.remove()

if rank == 0:
    show("block weight | before:", before)
    show("block weight | inside its forward:", seen["inside"])
    show("block weight | after forward:", after_forward[0], "| after backward:", after_backward[0])
    show("root weight  | after forward:", after_forward[1], "| after backward:", after_backward[1])
    show("gradient     |", kind(block.fc1.weight.grad))
# [rank 0] block weight | before: DTensor, local (64, 64)
# [rank 0] block weight | inside its forward: Tensor (256, 64)
# [rank 0] block weight | after forward: DTensor, local (64, 64) | after backward: DTensor, local (64, 64)
# [rank 0] root weight  | after forward: Tensor (4, 64) | after backward: DTensor, local (1, 64)
# [rank 0] gradient     | DTensor, local (64, 64)
```

| Moment | Block parameter | Root parameter |
|---|---|---|
| between steps | `DTensor`, your shard | `DTensor`, your shard |
| inside the module's `forward` | a normal `Tensor`, the full weight | a normal `Tensor`, the full weight |
| after forward | `DTensor` again | **still the full weight** |
| after backward | `DTensor` | `DTensor` |
| its `.grad` | `DTensor`, your shard of the averaged gradient | the same |

Your `forward` code never sees a `DTensor`: inside it the weights are ordinary tensors, which is why the model's code needs no changes. The input and the output of the model are ordinary tensors too.

---

## The training loop

```python
model = sharded_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # AFTER fully_shard: it must hold the sharded parameters

for step in range(31):
    x, y = make_batch(step)  # this rank's own batch
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()   # the gradients arrive already averaged over the ranks
    optimizer.step()  # every rank updates only its own shards
    if step % 15 == 0:
        show(f"step {step:2d}  loss {loss.item():.4f}")
# [rank 0] step  0  loss 1.5447
# [rank 0] step 15  loss 0.3031
# [rank 0] step 30  loss 0.1522
# [rank 1] step  0  loss 1.5612
# [rank 1] step 15  loss 0.2926
# [rank 1] step 30  loss 0.1156
# [rank 2] step  0  loss 1.4981
# [rank 2] step 15  loss 0.2971
# [rank 2] step 30  loss 0.1305
# [rank 3] step  0  loss 1.4404
# [rank 3] step 15  loss 0.2241
# [rank 3] step 30  loss 0.0852
```

- **The loop is the single-GPU loop.** All the communication happens inside `model(x)` and `loss.backward()`.
- **Each rank prints a different loss**: it is the loss on that rank's own batch. The gradient is the average over the four.
- **`optimizer.step()` is local.** The optimizer sees parameters and gradients that are `DTensor`s and updates this rank's shards. Its state (the AdamW moments) is sharded the same way.
- **The effective batch size is `batch size x number of ranks`**, here 128, as in DDP.

It gives the same result as one process training on the four batches together:

```python
model = sharded_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

torch.manual_seed(0)
plain = Net().to(device)  # a normal model with the same initial weights, trained in this one process
plain_optimizer = torch.optim.AdamW(plain.parameters(), lr=1e-3)

for step in range(30):
    x, y = make_batch(step)  # FSDP: this rank's batch of 32
    optimizer.zero_grad()
    F.cross_entropy(model(x), y).backward()
    optimizer.step()

    batches = [make_batch(step, r) for r in range(world_size)]  # one process: the 4 batches together, 128 samples
    xs, ys = torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])
    plain_optimizer.zero_grad()
    F.cross_entropy(plain(xs), ys).backward()
    plain_optimizer.step()

diff = max((p.full_tensor() - q).abs().max().item() for p, q in zip(model.parameters(), plain.parameters()))
show(f"largest weight difference after 30 steps: {diff:.1e}")
# [rank 0] largest weight difference after 30 steps: 8.0e-06
# [rank 1] largest weight difference after 30 steps: 8.0e-06
# [rank 2] largest weight difference after 30 steps: 8.0e-06
# [rank 3] largest weight difference after 30 steps: 8.0e-06
```

---

## Gradient clipping

Clipping scales all gradients down when their total norm is above `max_norm`. Under FSDP every rank holds only a piece of each gradient, so no rank can compute that norm alone: it is the norm over **all** pieces on **all** ranks.

Nothing special is needed. The gradients are `DTensor`s, so the normal `clip_grad_norm_` computes the global norm. It goes where it always goes, between `backward()` and `optimizer.step()`.

```python
from torch.nn.utils import clip_grad_norm_, get_total_norm

model = sharded_net()
x, y = make_batch(0)
F.cross_entropy(model(x), y).backward()

# what one rank can see alone: the norm of its own pieces of the gradients
local_norm = get_total_norm([p.grad.to_local() for p in model.parameters()])

# the normal function. It returns the norm BEFORE clipping
norm = clip_grad_norm_(model.parameters(), max_norm=0.5)

# measure again, to see what the clipping did
norm_after = get_total_norm([p.grad for p in model.parameters()])

show(f"norm of my pieces: {local_norm.item():.4f} | global norm: {norm.item():.4f} | after clipping: {norm_after.item():.4f}")
if rank == 0:
    show("returned as:", type(norm).__name__, norm.placements)
# [rank 0] norm of my pieces: 0.7027 | global norm: 1.5597 | after clipping: 0.5000
# [rank 0] returned as: DTensor (Replicate(),)
# [rank 1] norm of my pieces: 0.8393 | global norm: 1.5597 | after clipping: 0.5000
# [rank 2] norm of my pieces: 0.8681 | global norm: 1.5597 | after clipping: 0.5000
# [rank 3] norm of my pieces: 0.6934 | global norm: 1.5597 | after clipping: 0.5000
```

- **The norm of a rank's own pieces is different on every rank**, and none of them is the number to clip by.
- **The global norm is the same on every rank**: 1.5597, which is the four local norms combined, \\( \\sqrt{0.7027^2 + 0.8393^2 + 0.8681^2 + 0.6934^2} \\). Computing it takes a communication step, so `clip_grad_norm_` is a collective: call it on every rank.
- **After clipping the global norm is `max_norm`**: 0.5. Every rank scaled its pieces by the same factor.
- **The return value is a replicated `DTensor`, not a float.** `.item()` gives the number for a log. That is safe here because the placement is `Replicate()`, see [printing a DTensor](../02-device-mesh-and-dtensor.md#printing-and-logging).

---

## Mixed precision

On one GPU, mixed precision is [`torch.autocast`](../../02-training-techniques/01-mixed-precision.md): a context manager around the forward that picks a 16-bit dtype for each operation. Under FSDP2 there is a second way, built into `fully_shard`: a `MixedPrecisionPolicy`, passed as `mp_policy`. It casts the **weights** when they are gathered, so the `all_gather` itself is sent in 16 bits.

```python
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)  # the usual choice
for block in model.blocks:
    fully_shard(block, mp_policy=policy)
fully_shard(model, mp_policy=policy)
```

- **Pass the same policy to every `fully_shard` call**, as `sharded_net(mp_policy=policy)` does below. A group without it stays in `float32`.
- **`param_dtype=torch.bfloat16, reduce_dtype=torch.float32`** is what the [PyTorch FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) uses: compute and send the weights in `bfloat16`, average the gradients in full precision.
- **No `torch.autocast` and no `GradScaler` are needed with it.** `bfloat16` has the same range as `float32`, so the gradients do not underflow.
- Reference: [`MixedPrecisionPolicy` in the `fully_shard` docs (2.15)](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.MixedPrecisionPolicy).

> [!IMPORTANT]
> **The policy never changes what is stored.** Whatever `param_dtype` and `reduce_dtype` are, each rank's shards of the weights, of the gradients and of the optimizer state stay in the model's own dtype: `float32`, unless you cast the model yourself before `fully_shard`. `param_dtype` is only the dtype of the **gathered** weights, the temporary full copy a block computes with. So `model.state_dict()` and every checkpoint hold `float32` weights, and the optimizer steps in `float32`.

| | Policy decides it | With `param_dtype=bfloat16` |
|---|---|---|
| gathered weights, used to compute (temporary) | `param_dtype` | `bfloat16` |
| gradients while they are sent and averaged (temporary) | `reduce_dtype` | `float32`, or `bfloat16` if you set that |
| shard of the weights (stored), and so `model.state_dict()` | no | `float32` |
| shard of the gradients, `p.grad` (stored) | no | `float32` |
| optimizer state (stored) | no | `float32` |

Checked for no policy, for `reduce_dtype=torch.float32` and for `reduce_dtype=torch.bfloat16`: the stored shard, the gradient shard, every entry of `model.state_dict()` and AdamW's state were `float32` in all three.

### What the policy does

One step, looking at the dtypes inside a block:

```python
policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
model = sharded_net(mp_policy=policy)
block = model.blocks[0]

seen = {}
hook = block.fc1.register_forward_hook(
    lambda module, args, out: seen.update(weight=module.weight.dtype, input=args[0].dtype, output=out.dtype))

x, y = make_batch(0)
logits = model(x)
F.cross_entropy(logits.float(), y).backward()
hook.remove()

if rank == 0:
    show("inside forward:", seen)
    show("logits:", logits.dtype, "| stored shard:", block.fc1.weight.dtype, "| gradient shard:", block.fc1.weight.grad.dtype)
# [rank 0] inside forward: {'weight': torch.bfloat16, 'input': torch.bfloat16, 'output': torch.bfloat16}
# [rank 0] logits: torch.bfloat16 | stored shard: torch.float32 | gradient shard: torch.float32
```

- **Inside the block everything is `bfloat16`**: the gathered weight, the input (cast by FSDP), the output.
- **What is stored stays `float32`**, as said above. So nothing extra is needed for the optimizer: FSDP has the `float32` shards anyway.
- **The loss.** The logits come out in `bfloat16`. Cast them with `.float()` before the loss, as with autocast.

### The fields

`MixedPrecisionPolicy()` with no arguments casts nothing. That is the default of `fully_shard`.

| Field | Default | Meaning | Usual value |
|---|---|---|---|
| `param_dtype` | `None`: keep the original dtype | dtype of the gathered weights, so of the forward and backward computation. Also the dtype of the `all_gather`, which makes it half as large. Floating-point inputs of the module are cast to it. | `torch.bfloat16` |
| `reduce_dtype` | `None`: the parameter's own dtype | dtype in which gradients are sent and averaged (`reduce_scatter`, and the `all_reduce` of HSDP). | `torch.float32` |
| `output_dtype` | `None`: no cast | cast the module's floating-point outputs to this dtype. For models where different modules have different policies. | leave it |
| `cast_forward_inputs` | `True` | cast the module's floating-point inputs to `param_dtype`. | leave it |
| `param_dtype_override_fn` | `None` | keyword-only. A function called once per parameter that can keep single parameters in their original dtype: return the parameter's own dtype to keep it, `None` to use `param_dtype`. It must return the same on every rank. | leave it |

The first two are the ones to set. The last three are from the docstring, not run here.

> [!NOTE]
> Changed in torch 2.15: with `reduce_dtype=None`, gradients used to be reduced in `param_dtype`. They are now reduced in the parameter's own dtype (`float32` for `float32` weights). Set `reduce_dtype` explicitly and the version does not matter. (From the `MixedPrecisionPolicy` docstring.)

### `MixedPrecisionPolicy` or `torch.autocast`?

Both work under FSDP2, alone or together. The same step four ways, noting the dtype of every part:

```python
def dtypes_in_one_step(model, autocast):
    """Run one training step and note the dtype of everything that matters."""
    seen = {}
    real = (dist.all_gather_single, dist.reduce_scatter_single)

    def all_gather_single(output_tensor, input_tensor, **kwargs):
        seen.setdefault("all_gather", input_tensor.dtype)
        return real[0](output_tensor, input_tensor, **kwargs)

    def reduce_scatter_single(output, input, **kwargs):
        seen.setdefault("reduce_scatter", input.dtype)
        return real[1](output=output, input=input, **kwargs)

    dist.all_gather_single, dist.reduce_scatter_single = all_gather_single, reduce_scatter_single
    fc1 = model.blocks[0].fc1
    hook = fc1.register_forward_hook(lambda module, args, out: seen.update(weight=module.weight.dtype, activation=out.dtype))

    x, y = make_batch(0)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=autocast):
        logits = model(x)
        loss = F.cross_entropy(logits.float(), y)
    loss.backward()

    hook.remove()
    dist.all_gather_single, dist.reduce_scatter_single = real
    seen.update(stored=fc1.weight.dtype, grad=fc1.weight.grad.dtype)
    return seen, loss.item()


policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
runs = {
    "neither": dtypes_in_one_step(sharded_net(), autocast=False),
    "autocast only": dtypes_in_one_step(sharded_net(), autocast=True),
    "mp_policy only": dtypes_in_one_step(sharded_net(mp_policy=policy), autocast=False),
    "both": dtypes_in_one_step(sharded_net(mp_policy=policy), autocast=True),
}

if rank == 0:
    columns = ["all_gather", "weight", "activation", "reduce_scatter", "grad", "stored"]
    show(f"{'':15s}" + "".join(f"{c:>15s}" for c in columns) + f"{'loss':>9s}")
    for name, (seen, loss) in runs.items():
        show(f"{name:15s}" + "".join(f"{str(seen[c]).removeprefix('torch.'):>15s}" for c in columns) + f"{loss:9.4f}")
# [rank 0]                     all_gather         weight     activation reduce_scatter           grad         stored     loss
# [rank 0] neither                float32        float32        float32        float32        float32        float32   1.5447
# [rank 0] autocast only          float32        float32       bfloat16        float32        float32        float32   1.5448
# [rank 0] mp_policy only        bfloat16       bfloat16       bfloat16        float32        float32        float32   1.5448
# [rank 0] both                  bfloat16       bfloat16       bfloat16        float32        float32        float32   1.5448
```

- **`torch.autocast` alone works, with no change to the loop you know.** The activations are `bfloat16`. But the weights are gathered and sent in `float32`: the `all_gather` is as large as without mixed precision.
- **`mp_policy` alone gives `bfloat16` activations too, and halves the `all_gather`.** The gathered weights also take half the memory. This is what FSDP adds.
- **Both together** show the same dtypes here as the policy alone.
- **The gradients are sent in `float32` in every row**: without a policy that is the weights' own dtype, with one it is `reduce_dtype=torch.float32`.

| | `torch.autocast` | `MixedPrecisionPolicy` |
|---|---|---|
| What it is | a context manager around the forward | an argument of `fully_shard` |
| Where it casts | at each operation: it picks the dtype per op and keeps the sensitive ones in `float32` | at the edges of a module: the weights when they are gathered, the inputs when the module is entered. Everything inside runs in `param_dtype` |
| Weights in the forward | `float32`, cast inside the ops that run in 16 bits | `param_dtype` |
| Size of the `all_gather` | full | half |
| Gathered weights in memory | full | half |
| Changes to the loop | wrap the forward and the loss | none, but cast the logits with `.float()` before the loss |

- **Use the policy.** It saves what `autocast` saves and also halves the `all_gather`s, the communication FSDP adds to a step. On the [403M-parameter benchmark](./01-how-it-works.md#measured-memory-against-ddp) the `bfloat16` policy took the step from 955 ms to 653 ms, and the peak from 1.96 GiB to 1.88 GiB.
- **Adding `autocast` on top** keeps its per-operation choices for the ops it treats as sensitive. Whether that is needed depends on the model. It was not compared for these notes.
- **`float16` instead of `bfloat16`** needs loss scaling, as on one GPU. `param_dtype=torch.float16` with the usual [`GradScaler`](../../02-training-techniques/01-mixed-precision.md) calls (`scaler.scale(loss).backward()`, `scaler.unscale_(optimizer)`, clip, `scaler.step(optimizer)`, `scaler.update()`) trains under FSDP2. Prefer `bfloat16` when the GPU supports it: no scaler.
- **`autocast` with `torch.no_grad()`, and with [activation checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md) (`use_reentrant=False`)**, both ran correctly under `fully_shard`: the activations were `bfloat16` in the forward and again when the checkpointed block was recomputed in backward. The policy gave the same.

### A different policy per module

The policy belongs to one `fully_shard` call, so every group can have its own. `autocast` cannot do this without changing the model's code. Here block 1 stays in `float32` and the rest of the model runs in `bfloat16`:

```python
bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
fp32 = MixedPrecisionPolicy(param_dtype=torch.float32)  # casts this module's inputs to float32

torch.manual_seed(0)
model = Net().to(device)
for i, block in enumerate(model.blocks):
    fully_shard(block, mesh=mesh, mp_policy=fp32 if i == 1 else bf16)  # block 1 stays in float32
fully_shard(model, mesh=mesh, mp_policy=bf16)

seen = []
hooks = [block.fc1.register_forward_hook(
    lambda module, args, out, i=i: seen.append(f"block {i}: {str(out.dtype).removeprefix('torch.')}"))
    for i, block in enumerate(model.blocks)]

x, y = make_batch(0)
F.cross_entropy(model(x).float(), y).backward()
if rank == 0:
    show(" | ".join(seen))
# [rank 0] block 0: bfloat16 | block 1: float32 | block 2: bfloat16 | block 3: bfloat16
```

- **Write `param_dtype=torch.float32`, not an empty policy.** Block 1 receives a `bfloat16` activation from block 0. With `param_dtype` set, FSDP casts the block's inputs to it. An empty `MixedPrecisionPolicy()` casts nothing, and a `float32` weight then meets a `bfloat16` input: `RuntimeError: expected scalar type BFloat16 but found Float`.
- **The way back needs nothing.** Block 2's policy casts its inputs to `bfloat16` again.
- Use it for a module that is unstable in 16 bits, such as a final normalisation or an output layer.

---

## Gradient accumulation

[Gradient accumulation](../../02-training-techniques/05-gradient-accumulation.md) is several `backward()` calls before one `optimizer.step()`. Under FSDP2 the usual loop works with **no changes**: (`model` and `optimizer` are set up as in [the training loop](#the-training-loop), and `batches` is any iterable of `(x, y)`.)

```python
accum_steps = 4

for i, (x, y) in enumerate(batches):
    loss = F.cross_entropy(model(x), y) / accum_steps
    loss.backward()                        # gradients add up in .grad, as shards
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

Every `backward()` sends the gradients (`reduce_scatter`), and only the last one of a group has to. To skip the others, add **one line**:

```python
accum_steps = 4

for i, (x, y) in enumerate(batches):
    last = (i + 1) % accum_steps == 0
    model.set_requires_gradient_sync(last)  # send the gradients only on the last batch of a group
    loss = F.cross_entropy(model(x), y) / accum_steps
    loss.backward()
    if last:
        optimizer.step()
        optimizer.zero_grad()
```

```text
                 batch 1     batch 2     batch 3     batch 4
plain            backward    backward    backward    backward    optimizer.step()
                 + send      + send      + send      + send                         4 sends

sync only last   backward    backward    backward    backward    optimizer.step()
                 (local)     (local)     (local)     + send                         1 send
```

- **`set_requires_gradient_sync(False)`**: no `reduce_scatter` after backward. The gradient stays on the rank, unreduced, and the next batch adds to it.
- **`set_requires_gradient_sync(True)`** on the last batch: one `reduce_scatter` sends everything accumulated so far, not only the last batch.
- **The result is the same.** Both loops end with the same weights, and the second sends a quarter as often: with 8 batches and 5 groups, 10 `reduce_scatter`s instead of 40 (both run and counted).
- **It is FSDP2's `no_sync()`.** [DDP](../03-ddp/02-usage.md#gradient-accumulation) has a `with ddp_model.no_sync():` block. Here it is a setter on the model, and it stays set until you change it.
- **It costs memory, so it is often not worth it.** The unsynced gradient is kept at **full size** on every rank, not as a shard (from the docstring). That is the memory FSDP exists to save. When memory is tight, use the first loop.
- **The `all_gather`s of the weights are not skipped** in either loop. Every forward and backward still needs the weights.

---

## Evaluation and inference

`model(x)` under `torch.no_grad()` works with no changes. It still gathers every group on every call. For many evaluation batches, gather once and keep the weights:

```python
model = sharded_net()
x, _ = make_batch(0)
real_all_gather = dist.all_gather_single
gathers = []


def counting_all_gather(*args, **kwargs):
    gathers.append(1)
    return real_all_gather(*args, **kwargs)


dist.all_gather_single = counting_all_gather
model.eval()

# 1. Nothing special: it works, and gathers every group on every forward
with torch.no_grad():
    out = model(x)
default_gathers = len(gathers)

# 2. Many eval batches: gather once and keep the full weights
model.set_reshard_after_forward(False)  # recursive: for every FSDP module below
with torch.no_grad():
    model(x)                            # this forward gathers everything, and keeps it
    gathers.clear()
    out_kept = model(x)                 # this one needs no communication
kept_gathers = len(gathers)
all_full = all(not isinstance(p, DTensor) for p in model.parameters())

# 3. Back to training: restore the defaults and give the memory back
model.set_reshard_after_forward(True)                  # all FSDP modules ...
model.set_reshard_after_forward(False, recurse=False)  # ... except the root, whose default is False
for module in model.modules():
    if isinstance(module, FSDPModule):
        module.reshard()                               # not recursive: one call per FSDP module
model.train()
dist.all_gather_single = real_all_gather

if rank == 0:
    show("all_gathers per forward | default:", default_gathers, "| weights kept:", kept_gathers)
    show("weights full while kept:", all_full, "| same output:", torch.allclose(out, out_kept),
         "| sharded again:", all(isinstance(p, DTensor) for p in model.parameters()))
# [rank 0] all_gathers per forward | default: 5 | weights kept: 0
# [rank 0] weights full while kept: True | same output: True | sharded again: True
```

- **`set_reshard_after_forward(False)`** makes every forward keep what it gathered. The first forward gathers everything, later ones communicate nothing.
- **This needs the memory of the full model on every GPU.** If that does not fit, stay with the default.
- **`reshard()` and `unshard()` are not recursive.** They act on the groups of the module you call them on, so loop over `model.modules()`.

---

## `FSDPModule` methods

After `fully_shard`, the module has these methods. The ones marked * were not run for these notes: their description is from the docstring.

| Method | What it does |
|---|---|
| `unshard()` | Gather this module's groups now. Not recursive. |
| `reshard()` | Free the gathered weights of this module's groups. Not recursive. |
| `set_reshard_after_forward(bool, recurse=True)` | Change `reshard_after_forward` at runtime. |
| `set_requires_gradient_sync(bool, recurse=True)` | Turn the gradient reduction on or off, for [gradient accumulation](#gradient-accumulation). |
| `set_requires_all_reduce(bool, recurse=True)` | [HSDP](./04-tuning-and-gotchas.md#hsdp-replicate-and-shard) only: turn the `all_reduce` between replicas on or off. |
| `set_modules_to_forward_prefetch(modules)`, `set_modules_to_backward_prefetch(modules)` | Start gathering other groups early. See [prefetching](./04-tuning-and-gotchas.md#prefetching). |
| `set_reshard_after_backward(bool, recurse=True)` * | Keep the gathered weights after backward too. Saves the next forward's `all_gather` during gradient accumulation, at the cost of memory. |
| `set_unshard_in_backward(bool)` * | Skip the `all_gather` in backward for a group whose weights are not needed to compute gradients (an embedding, for example). |
| `set_is_last_backward(bool)` * | For several `backward()` calls per step: tell FSDP which one is the last. |
| `reset_iter_state()` * | Call on the root after an exception inside forward or backward, before running the next step. |
---

## Lightning

Lightning has the same problem and the same answer. A model created in `__init__` exists in full before any strategy can shard it. So the layers are created in the **`configure_model`** hook instead, which Lightning calls in every process after the process group and the mesh exist. `fully_shard` goes there too.

FSDP2 is used through `ModelParallelStrategy`. From the Lightning 2.6 source and docs, not run here:

```python
import lightning as L
from lightning.pytorch.strategies import ModelParallelStrategy
from torch.distributed.fsdp import fully_shard


class LitNet(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = None                         # no layers here

    def configure_model(self):
        if self.model is not None:                # called again for validate / test: must be a no-op then
            return
        self.model = Net()
        mesh = self.device_mesh["data_parallel"]  # the mesh Lightning built
        for block in self.model.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(self.model, mesh=mesh)

    def configure_optimizers(self):               # runs after configure_model
        return torch.optim.AdamW(self.model.parameters(), lr=1e-3)


trainer = L.Trainer(
    accelerator="gpu", devices=4,
    strategy=ModelParallelStrategy(data_parallel_size=4, tensor_parallel_size=1),
)
```

| PyTorch | Lightning |
|---|---|
| build the model after `init_process_group`, then `fully_shard` | create the layers and call `fully_shard` in `configure_model()` |
| `init_device_mesh(...)` | `self.device_mesh`, a 2D mesh with the dims `"data_parallel"` and `"tensor_parallel"` |
| optimizer after `fully_shard` | `configure_optimizers()` runs after `configure_model()` |
| `dcp.save` | `save_distributed_checkpoint=True` (the default): every rank writes its own shards |

- **`configure_model` must be idempotent.** It is called once per stage (fit, validate, test) in the same process, so return early when the model exists.
- **`ModelParallelStrategy` refuses to run without `configure_model`**: it raises a `TypeError`.
- **Set the sizes yourself on one machine.** The defaults are `data_parallel_size` = number of nodes and `tensor_parallel_size` = GPUs per node. For plain FSDP over 4 GPUs of one machine that has to be `data_parallel_size=4, tensor_parallel_size=1`.
- **`FSDPStrategy` (`strategy="fsdp"`) is the older one**: it wraps the model in [FSDP1](../04-fsdp1/intro.md). `ModelParallelStrategy` is the one for `fully_shard`, and it is marked experimental.

Next: [Checkpointing](./03-checkpointing.md).
