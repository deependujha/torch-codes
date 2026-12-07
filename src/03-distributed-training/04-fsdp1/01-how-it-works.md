# How It Works

FSDP1 does what [FSDP2](../05-fsdp2/01-how-it-works.md) does: store a piece of everything, gather a block's weights right before it runs, reduce-scatter its gradients right after its backward. This page is about the two things it does differently: it **wraps** modules, and it shards a **flat parameter**.

```python
model = FSDP(model, auto_wrap_policy=ModuleWrapPolicy({Block}))
```

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro, and the model from the [usage page](./02-usage.md#setup-for-these-pages). Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## A wrapper around the module

`FSDP(module)` returns a **new module** that contains yours. With an `auto_wrap_policy`, it also puts a wrapper around every submodule the policy selects.

<img src="images/fsdp1_wrapper_vs_fsdp2_in_place.svg" alt="Left, FSDP1: an FSDP wrapper contains the Net, and inside the Net every Block is again inside its own FSDP wrapper. Each wrapper owns one flat parameter. Right, FSDP2: the Net and its Blocks stay where they are, their classes become FSDPNet and FSDPBlock, and each is one group." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
torch.manual_seed(0)
net = Net().to(device)
model = FSDP(net, auto_wrap_policy=ModuleWrapPolicy({Block}))  # wraps every Block, then the root

if rank == 0:
    block = model.module.blocks[0]
    show("model:", type(model).__name__, "| model.module:", type(model.module).__name__,
         "| a block:", type(block).__name__, "| block.module:", type(block.module).__name__)
    for name, param in model.named_parameters():
        show(f"{name:66s} {tuple(param.shape)}")
whole = sum(p.numel() for p in Net().parameters())
show("numbers stored on this rank:", sum(p.numel() for p in model.parameters()), "| in the whole model:", whole)
# [rank 0] model: FullyShardedDataParallel | model.module: Net | a block: FullyShardedDataParallel | block.module: Block
# [rank 0] _fsdp_wrapped_module._flat_param                                   (401,)
# [rank 0] _fsdp_wrapped_module.blocks.0._fsdp_wrapped_module._flat_param     (8304,)
# [rank 0] _fsdp_wrapped_module.blocks.1._fsdp_wrapped_module._flat_param     (8304,)
# [rank 0] _fsdp_wrapped_module.blocks.2._fsdp_wrapped_module._flat_param     (8304,)
# [rank 0] _fsdp_wrapped_module.blocks.3._fsdp_wrapped_module._flat_param     (8304,)
# [rank 0] numbers stored on this rank: 33617 | in the whole model: 134468
# [rank 1] numbers stored on this rank: 33617 | in the whole model: 134468
# [rank 2] numbers stored on this rank: 33617 | in the whole model: 134468
# [rank 3] numbers stored on this rank: 33617 | in the whole model: 134468
```

- **Each wrapper is an "FSDP unit"**: the counterpart of a group in FSDP2. It owns the parameters below it that no inner wrapper owns. Here that is one unit per block, and the root unit with the embedding and the head.
- **The model now has 5 parameters**, one per unit, and all of them are 1D. `fc1.weight` is no longer in the list.
- **`.module` reaches through a wrapper**: `model.module` is your `Net`, and `model.module.blocks[0].module` is a `Block`.

---

## The flat parameter

A unit takes all its tensors, flattens them, joins them end to end into one long vector, pads it so that it divides evenly, and cuts it into one piece per rank.

<img src="images/fsdp1_flat_parameter_vs_fsdp2_per_parameter.svg" alt="Top, FSDP1: four tensors of 12, 4, 8 and 2 numbers are joined into one strip of 26 numbers plus 2 of padding, and cut into four pieces of 7. Rank 1's piece holds the last numbers of the first tensor and the first numbers of the second. Bottom, FSDP2: each tensor is cut by itself along its first dimension, so a rank holds whole rows, and a tensor with only two rows gives ranks 2 and 3 nothing." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The numbers are the ones printed below.*

To see which numbers land where, fill a small unit with `0, 1, 2, ...` in order and look at each rank's piece:

```python
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

unit = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2)).to(device)  # 12 + 4 + 8 + 2 = 26 numbers

# number every element 0, 1, 2, ... in the order the parameters are listed
start = 0
with torch.no_grad():
    for p in unit.parameters():
        p.copy_(torch.arange(start, start + p.numel(), dtype=p.dtype, device=device).reshape(p.shape))
        start += p.numel()
sizes = {name: p.numel() for name, p in unit.named_parameters()}

model = FSDP(unit)  # one FSDP unit: one flat parameter
flat = next(model.parameters())
if rank == 0:
    show("tensors, in order:", sizes)
show("my shard of the flat parameter:", [int(v) for v in flat.tolist()])
# [rank 0] tensors, in order: {'0.weight': 12, '0.bias': 4, '1.weight': 8, '1.bias': 2}
# [rank 0] my shard of the flat parameter: [0, 1, 2, 3, 4, 5, 6]
# [rank 1] my shard of the flat parameter: [7, 8, 9, 10, 11, 12, 13]
# [rank 2] my shard of the flat parameter: [14, 15, 16, 17, 18, 19, 20]
# [rank 3] my shard of the flat parameter: [21, 22, 23, 24, 25, 0, 0]
```

- **A rank's piece ignores the tensors' borders.** Rank 1 holds the numbers 7 to 13: the last 5 of `0.weight` and the first 2 of `0.bias`. Rank 3 holds the last 3 of `1.weight`, both numbers of `1.bias`, and two zeros of padding.
- **Nothing in the piece is a usable weight.** It is a slice of a vector. This is why inspecting or changing weights in FSDP1 always goes through a gather.
- **FSDP2 dropped this.** There every tensor is cut by itself along its first dim, so a rank holds whole rows of each weight. See the [comparison](./03-fsdp1-vs-fsdp2.md#what-is-different).

---

## During a step

```python
model = wrapped_net()
block = model.module.blocks[0]    # an FSDP unit
flat = next(block.parameters())   # its one parameter

seen = {}
hook = block.module.fc1.register_forward_hook(
    lambda module, args, out: seen.update(inside=f"{type(module.weight).__name__} {tuple(module.weight.shape)}"))

x, y = make_batch(0)
before = tuple(flat.shape)
F.cross_entropy(model(x), y).backward()
hook.remove()

if rank == 0:
    show("flat parameter of the block, before:", before, "| fc1.weight inside forward:", seen["inside"])
    show("after backward: flat parameter", tuple(flat.shape), "| its gradient", tuple(flat.grad.shape))
# [rank 0] flat parameter of the block, before: (8304,) | fc1.weight inside forward: Tensor (256, 64)
# [rank 0] after backward: flat parameter (8304,) | its gradient (8304,)
```

- **Before forward** the unit holds its piece of the flat parameter.
- **Inside forward** the pieces have been gathered, and `fc1.weight` exists again with its real shape. It is a view into the gathered flat parameter, not a parameter of its own.
- **After backward** the unit is back to its piece, and the gradient is a piece of the same size: the reduce-scattered, averaged gradient.

The order of the collectives in a step is the same as in FSDP2. See the [trace there](../05-fsdp2/01-how-it-works.md#a-whole-step).

---

## Seeing the real weights

Because a rank only has a slice of a vector, reading a weight or a gradient needs a gather. `summon_full_params` does that for a block of code:

```python
model = wrapped_net()
x, y = make_batch(0)
F.cross_entropy(model(x), y).backward()

with FSDP.summon_full_params(model):  # a collective: gathers every unit
    w = model.module.blocks[0].module.fc1.weight
    inside = f"fc1.weight {tuple(w.shape)}"
    names = [name for name, _ in model.named_parameters()][:3]

if rank == 0:
    show("inside:", inside, "| names:", names)
    show("outside again:", [tuple(p.shape) for p in model.parameters()][:2])
# [rank 0] inside: fc1.weight (256, 64) | names: ['embed.weight', 'embed.bias', 'blocks.0.norm.weight']
# [rank 0] outside again: [(401,), (8304,)]
```

- It is a collective: call it on every rank.
- Inside, the original parameters and their names are back. Outside, the flat pieces return.
- It cannot be used inside a forward or backward pass.
- `with_grads=True` also gathers the gradients. It only works on a model wrapped with `use_orig_params=True`. Otherwise it raises `NotImplementedError`.

---

## Sharding strategies

FSDP1 chooses the memory and communication trade-off with one enum per wrapper.

| `ShardingStrategy` | Weights | In FSDP2 terms |
|---|---|---|
| `FULL_SHARD` (default) | sharded. Gathered for forward, freed, gathered again for backward | `reshard_after_forward=True` |
| `SHARD_GRAD_OP` | sharded between steps. Gathered for forward and kept until backward is done | `reshard_after_forward=False` |
| `NO_SHARD` | not sharded: every rank has everything, gradients are all-reduced. This is DDP | not FSDP |
| `HYBRID_SHARD` | `FULL_SHARD` inside a group of ranks, replicated across groups | [HSDP](../05-fsdp2/04-tuning-and-gotchas.md#hsdp-replicate-and-shard) on a 2D mesh |

One training step with each, counting the collectives (the helper is on the [usage page](./02-usage.md#setup-for-these-pages)):

```python
for strategy in (ShardingStrategy.FULL_SHARD, ShardingStrategy.SHARD_GRAD_OP, ShardingStrategy.NO_SHARD):
    model = wrapped_net(sharding_strategy=strategy)
    stored = sum(p.numel() for p in model.parameters())
    counts = collectives_in_one_step(model)
    if rank == 0:
        show(f"{strategy.name:14s} numbers stored on this rank: {stored:6d} | {counts}")
# [rank 0] FULL_SHARD     numbers stored on this rank:  33617 | {'all_gather': 9, 'reduce_scatter': 5, 'all_reduce': 0}
# [rank 0] SHARD_GRAD_OP  numbers stored on this rank:  33617 | {'all_gather': 5, 'reduce_scatter': 5, 'all_reduce': 0}
# [rank 0] NO_SHARD       numbers stored on this rank: 134468 | {'all_gather': 0, 'reduce_scatter': 0, 'all_reduce': 5}
```

- **`FULL_SHARD` and `SHARD_GRAD_OP`** both store a quarter of the model, 33,617 of 134,468 numbers. They differ in the gathers: 9 against 5. That is FSDP2's default against `reshard_after_forward=False`, with the [same counts](../05-fsdp2/04-tuning-and-gotchas.md#keep-the-weights-between-forward-and-backward).
- **`NO_SHARD`** stores everything, and one `all_reduce` per unit replaces both other collectives. It also prints a `FutureWarning`: "The `NO_SHARD` sharding strategy is deprecated. If having issues, please use `DistributedDataParallel` instead."

And `HYBRID_SHARD` on a 2 x 2 mesh:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh_2d = init_device_mesh(device, (2, 2), mesh_dim_names=("replicate", "shard"))
model = wrapped_net(sharding_strategy=ShardingStrategy.HYBRID_SHARD, device_mesh=mesh_2d)
stored = sum(p.numel() for p in model.parameters())
counts = collectives_in_one_step(model)
if rank == 0:
    show(f"HYBRID_SHARD   numbers stored on this rank: {stored:6d} | {counts}")
# [rank 0] HYBRID_SHARD   numbers stored on this rank:  67234 | {'all_gather': 9, 'reduce_scatter': 5, 'all_reduce': 5}
```

Each rank stores half of the model: a copy is split over the 2 ranks of a shard group. The `all_reduce` between the two copies appears, as in FSDP2's HSDP.

---

## It needs a GPU

FSDP1 refuses to start without an accelerator. This one snippet was run on 4 CPU processes:

```python
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

try:
    FSDP(nn.Linear(4, 4))
    result = "wrapped"
except RuntimeError as e:
    result = f"RuntimeError: {e}"
if rank == 0:
    show(result)
# [rank 0] RuntimeError: FSDP needs a non-CPU accelerator device, but no accelerator device is detected.
```

FSDP2 runs on CPU with the `gloo` backend, which is handy for tests.

Next: [Usage](./02-usage.md).
