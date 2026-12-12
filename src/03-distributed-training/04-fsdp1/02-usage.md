# Usage

Wrap the model, create the optimizer afterwards, and train as usual. What differs from a normal loop is everything that needs the *real* weights or the *global* gradient: clipping, inspection and state dicts each have an FSDP1 method of their own.

```python
model = FSDP(Net().to(device), auto_wrap_policy=ModuleWrapPolicy({Block}))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Outputs: 4x Tesla T4 (`nccl`), torch 2.15. FSDP1 does not run on CPU.

---

## Setup for these pages

The same model and batches as on the [FSDP2 pages](../05-fsdp2/02-usage.md#setup-for-these-pages), so that the numbers can be compared.

```python
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy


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


def wrapped_net(seed=0, **fsdp_kwargs):
    """A fresh Net wrapped with FSDP1: every Block becomes its own FSDP unit, the root wraps what is left."""
    torch.manual_seed(seed)  # the same initial weights on every rank
    fsdp_kwargs.setdefault("auto_wrap_policy", ModuleWrapPolicy({Block}))
    return FSDP(Net().to(device), **fsdp_kwargs)
```

Two more helpers, used further down. One counts the collectives of a training step:

```python
def collectives_in_one_step(model):
    """Run one training step and count the collectives FSDP issues on this rank."""
    counts = {"all_gather": 0, "reduce_scatter": 0, "all_reduce": 0}
    real = (dist.all_gather_single, dist.reduce_scatter_single, dist.all_reduce)

    def counted(name, fn):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return fn(*args, **kwargs)
        return wrapper

    dist.all_gather_single, dist.reduce_scatter_single, dist.all_reduce = [counted(n, f) for n, f in zip(counts, real)]
    x, y = make_batch(0)
    F.cross_entropy(model(x), y).backward()
    dist.all_gather_single, dist.reduce_scatter_single, dist.all_reduce = real
    return counts
```

The other is for [checkpoints](#checkpoints):

```python
import os

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful


class AppState(Stateful):
    """Everything to save, as one object. DCP calls state_dict() to save and load_state_dict() to load."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def state_dict(self):
        model_state, optim_state = get_state_dict(self.model, self.optimizer)
        return {"model": model_state, "optim": optim_state}

    def load_state_dict(self, state):
        set_state_dict(self.model, self.optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])


def train(model, optimizer, steps):
    """Train on the given step numbers and return the last loss."""
    for step in steps:
        x, y = make_batch(step)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    return loss.item()


def fingerprint(model):
    """One number that depends on every weight: the output for a fixed input."""
    with torch.no_grad():
        return round(model(torch.ones(1, 20, device=device)).sum().item(), 5)
```

---

## Wrapping

An FSDP **unit** is one `FullyShardedDataParallel` wrapper with one flat parameter: the tensors it owns are gathered together and freed together. Wrapping is deciding which modules get a wrapper of their own. It is FSDP1's version of "which modules do I call `fully_shard` on".

### The order: inner first, root last

The same rule as in FSDP2, and for the same reason: **a unit owns every parameter below it that no inner unit has taken yet.**

```text
FSDP2                                      FSDP1
for block in model.blocks:                 for i, block in enumerate(model.blocks):
    fully_shard(block)                         model.blocks[i] = FSDP(block)      # the inner units first
fully_shard(model)       # the root        model = FSDP(model)                    # the root: what is left
```

- **The root wrapper is always there.** It owns what no inner unit took (here the embedding and the head), and it is the object you train.
- **The other way round does not work.** A root wrapped first has already put every parameter into its own flat parameter. There is nothing left for an inner wrapper.
- **In practice nobody writes that loop.** You pass `auto_wrap_policy` to the one outer `FSDP(...)` call. It walks the module tree bottom-up (post-order: children before their parent), wraps every module the policy picks, and then the outer call wraps the root. From `wrap.py`: "Since the wrapping proceeds bottom up, each FSDP instance manages the parameters in its subtree excluding any already managed by a child FSDP instance."
- **The inner wrappers get the root's arguments** (`sharding_strategy`, `mixed_precision`, ...), unless a `CustomPolicy` overrides them.

### `auto_wrap_policy`

All of these are in `torch.distributed.fsdp.wrap`.

| Policy | Wraps | How you write it |
|---|---|---|
| `None` (the default) | nothing but the root: the whole model is **one** unit, gathered at once. No memory saved at the peak | `FSDP(model)` |
| `ModuleWrapPolicy({Block, ...})` | every module that is an instance of one of the classes | `FSDP(model, auto_wrap_policy=ModuleWrapPolicy({Block}))` |
| `transformer_auto_wrap_policy` | the same thing, as an older function. The source: "See `_module_wrap_policy`" | `functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Block})` |
| `size_based_auto_wrap_policy` | by size: a module becomes a unit once the parameters below it that are not in a unit yet reach `min_num_params` | `functools.partial(size_based_auto_wrap_policy, min_num_params=int(1e8))` |
| `CustomPolicy(fn)` | whatever `fn(module)` says: `False` no, `True` yes, or a `dict` of constructor arguments to wrap **with those arguments changed** | `CustomPolicy(lambda m: isinstance(m, Block))` |
| `lambda_auto_wrap_policy` | older function form of the `True` / `False` case | `functools.partial(lambda_auto_wrap_policy, lambda_fn=...)` |
| your own callable | see below | `policy(module, recurse, nonwrapped_numel) -> bool` |

- **`ModuleWrapPolicy` is the one to use**, and what most code after 2023 has. `transformer_auto_wrap_policy` with `functools.partial` is how the same thing was written before, and is what older tutorials and repos show. Read both as "one unit per transformer block".
- **`size_based_auto_wrap_policy`** was the first policy (its default threshold is `1e8` parameters). It never wraps an `nn.ModuleList` or `nn.ModuleDict` by itself, and it does not go inside an `nn.MultiheadAttention`. It is hard to predict which modules end up as units, which is why the class-based policy replaced it.
- **`CustomPolicy` with a dict** is how one model gets units with different settings:

  ```python
  def choose(module):
      if module is last:
          return {"sharding_strategy": ShardingStrategy.SHARD_GRAD_OP}  # wrap, with this argument changed
      return isinstance(module, Block)                                  # True: wrap with the root's arguments


  model = FSDP(net, auto_wrap_policy=CustomPolicy(choose))
  ```

- **The plain-callable form.** FSDP calls the policy twice per module during its walk down the tree:

  | `recurse` | The question | What to return |
  |---|---|---|
  | `True` | "should I keep going down into this module's children?" | almost always `True` |
  | `False` | "should **this** module become a unit?" | your decision |

  `nonwrapped_numel` is the number of parameters under the module that no unit has taken yet. Only the size-based policy uses it.

### `wrap` and `enable_wrap`

A third way: the **model's own code** marks the layers that should become units, and a context manager decides whether the marks do anything.

```python
from torch.distributed.fsdp.wrap import enable_wrap, wrap


class MarkedNet(Net):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(wrap(block) for block in self.blocks)  # a mark


plain = MarkedNet()                           # outside the context: wrap() returns the module as it is

with enable_wrap(wrapper_cls=FSDP, device_id=torch.cuda.current_device()):
    marked = MarkedNet()                      # inside: every wrap(...) becomes FSDP(..., device_id=...)
model = FSDP(marked, device_id=torch.cuda.current_device())  # the root, as always
```

- **`wrap(module)`** returns `FSDP(module, **kwargs)` when called inside an `enable_wrap` context, and the module unchanged otherwise. So the same model class works with and without FSDP.
- **`enable_wrap(wrapper_cls=FSDP, **kwargs)`** supplies the constructor arguments for every `wrap` inside it. Arguments given to `wrap(module, ...)` itself win over them.
- **Why it exists: memory while building.** A layer is sharded the moment it is created, before the next one exists, so the full model is never in memory at once. The docstring: "wrapping large layers so that they get sharded (in-place) during initialization, to avoid running out of system memory". It is FSDP1's answer to the problem FSDP2 solves with [the `meta` device](../05-fsdp2/02-usage.md#a-model-that-does-not-fit-on-one-gpu).
- **This is what Lightning's `configure_model` runs inside.** See [Lightning](#lightning).
- Contexts cannot be nested.

### Rules

- **Parameters shared by two modules must be in the same unit** (tied input and output embeddings, for example). Leave both to the root, or wrap a module that contains both.
- **A policy refuses a model that already has wrapped children**: `Child module ... is already wrapped`. Wrap by hand or with a policy, not both. (Lightning drops the policy with a warning in that case.)
- **Create the optimizer after wrapping**, from the wrapped model. See [`use_orig_params`](#use_orig_params).

### Constructor arguments

All descriptions from the docstring.

| Argument | Default | Meaning |
|---|---|---|
| `sharding_strategy` | `FULL_SHARD` | See [sharding strategies](./01-how-it-works.md#sharding-strategies). |
| `auto_wrap_policy` | `None` | See above. |
| `mixed_precision` | `None` | [Mixed precision](#mixed-precision). |
| `device_mesh` | `None` | A `DeviceMesh` instead of process groups. Needed for `HYBRID_SHARD` with a 2D mesh. |
| `use_orig_params` | `False` | Expose the original parameters instead of the flat ones. See [below](#use_orig_params). |
| `cpu_offload` | `None` | `CPUOffload(offload_params=True)` keeps the shards and gradients in CPU memory. |
| `backward_prefetch` | `BACKWARD_PRE` | Start gathering the next unit before the current unit's backward. |
| `forward_prefetch` | `False` | The same for forward. |
| `limit_all_gathers` | `True` | Never have more than two units gathered at once. |
| `sync_module_states` | `False` | Broadcast rank 0's weights to all ranks while wrapping. Needed when only rank 0 loaded a checkpoint. |
| `ignored_modules`, `ignored_states` | `None` | Modules or parameters FSDP should leave alone. |

---

## The training loop

```python
model = wrapped_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # AFTER wrapping: it must hold the flat parameters

for step in range(31):
    x, y = make_batch(step)
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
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

- The loop is the same as for FSDP2, and so are the losses: compare with the [FSDP2 usage page](../05-fsdp2/02-usage.md#the-training-loop). Both average the same gradients.
- `optimizer.step()` updates this rank's flat pieces.

---

## Gradient clipping

The gradients are pieces of flat vectors, and they are plain tensors. `torch.nn.utils.clip_grad_norm_` has no way to know that the rest is on other ranks. FSDP1 has its own method:

```python
model = wrapped_net()
x, y = make_batch(0)
F.cross_entropy(model(x), y).backward()

local_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e9)  # WRONG: only this rank's shards
global_norm = model.clip_grad_norm_(max_norm=0.5)                              # FSDP1's own method: all ranks
show(f"torch.nn.utils.clip_grad_norm_: {local_norm.item():.4f} | model.clip_grad_norm_: {global_norm.item():.4f}")
# [rank 0] torch.nn.utils.clip_grad_norm_: 0.4261 | model.clip_grad_norm_: 1.5597
# [rank 1] torch.nn.utils.clip_grad_norm_: 0.4087 | model.clip_grad_norm_: 1.5597
# [rank 2] torch.nn.utils.clip_grad_norm_: 0.6836 | model.clip_grad_norm_: 1.5597
# [rank 3] torch.nn.utils.clip_grad_norm_: 1.2715 | model.clip_grad_norm_: 1.5597
```

- The function from `torch.nn.utils` returns a different number on every rank. Each is the norm of that rank's pieces only.
- `model.clip_grad_norm_` returns `1.5597` everywhere: the true norm. FSDP2 reported the same value for the same batch.

> [!WARNING]
> `torch.nn.utils.clip_grad_norm_` on an FSDP1 model does not fail. Every rank clips by the norm of its own piece, so the ranks scale their gradients differently. Use `model.clip_grad_norm_`.

---

## Mixed precision

```python
model = wrapped_net(mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
block = model.module.blocks[0]
flat = next(block.parameters())

seen = {}
hook = block.module.fc1.register_forward_hook(
    lambda module, args, out: seen.update(weight=module.weight.dtype, input=args[0].dtype, output=out.dtype))

x, y = make_batch(0)
logits = model(x)
F.cross_entropy(logits.float(), y).backward()
hook.remove()

if rank == 0:
    show("inside forward:", seen)
    show("logits:", logits.dtype, "| stored shard:", flat.dtype, "| gradient shard:", flat.grad.dtype)
# [rank 0] inside forward: {'weight': torch.bfloat16, 'input': torch.bfloat16, 'output': torch.bfloat16}
# [rank 0] logits: torch.bfloat16 | stored shard: torch.float32 | gradient shard: torch.float32
```

- As in FSDP2, the weights are cast when they are gathered, and the stored pieces stay `float32`.
- `MixedPrecision` also has `buffer_dtype`, `keep_low_precision_grads`, `cast_forward_inputs` and `cast_root_forward_inputs`.
- **Set `reduce_dtype` explicitly.** In FSDP1, leaving it `None` reduces gradients in `param_dtype`. FSDP2 changed that default in torch 2.15 (from the docstrings).

---

## Gradient accumulation

`no_sync()` is a context manager on the **root** wrapper. Inside it, backward does no gradient communication.

```python
model = wrapped_net()
accum_steps = 4

for i in range(accum_steps):
    x, y = make_batch(i)
    if i < accum_steps - 1:
        with model.no_sync():  # no gradient communication inside
            (F.cross_entropy(model(x), y) / accum_steps).backward()
    else:
        (F.cross_entropy(model(x), y) / accum_steps).backward()  # the last one reduces everything accumulated

reference = wrapped_net()
for i in range(accum_steps):
    x, y = make_batch(i)
    (F.cross_entropy(reference(x), y) / accum_steps).backward()

same = all(torch.allclose(p.grad, q.grad, atol=1e-6) for p, q in zip(model.parameters(), reference.parameters()))
show("same gradient as syncing every time:", same)
# [rank 0] same gradient as syncing every time: True
# [rank 1] same gradient as syncing every time: True
# [rank 2] same gradient as syncing every time: True
# [rank 3] same gradient as syncing every time: True
```

- The gradients accumulate unreduced, at full size, until the first backward outside the context. That backward reduces everything.
- This uses more memory than syncing every time: a full gradient instead of a piece (from the docstring).

---

## State dicts

FSDP1 can produce three kinds of state dict. The kind is switched with a context manager.

```python
import warnings

from torch.distributed.fsdp import StateDictType

model = wrapped_net()


def first_block_entry(state_dict):
    key = next(k for k in state_dict if "blocks.0" in k)
    return f"{key}: {type(state_dict[key]).__name__} {tuple(state_dict[key].shape)}"


full = first_block_entry(model.state_dict())  # the default type is FULL_STATE_DICT
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        sharded = first_block_entry(model.state_dict())
    with FSDP.state_dict_type(model, StateDictType.LOCAL_STATE_DICT):
        local = first_block_entry(model.state_dict())

if rank == 0:
    show("FULL   ", full)
    show("SHARDED", sharded)
    show("LOCAL  ", local)
    show(caught[0].category.__name__ + ":", str(caught[0].message).split(" Please")[0])
# [rank 0] FULL    blocks.0.norm.weight: Tensor (64,)
# [rank 0] SHARDED blocks.0.norm.weight: ShardedTensor (64,)
# [rank 0] LOCAL   blocks.0._flat_param: ShardedTensor (33216,)
# [rank 0] FutureWarning: FSDP.state_dict_type() and FSDP.set_state_dict_type() are being deprecated.
```

| `StateDictType` | Values | Notes |
|---|---|---|
| `FULL_STATE_DICT` (default) | normal tensors, the whole model | Every rank gathers everything. Loads into a model without FSDP. |
| `SHARDED_STATE_DICT` | this rank's part of each original tensor | For distributed checkpoints. |
| `LOCAL_STATE_DICT` | this rank's flat pieces | Only meaningful to the same FSDP1 setup. |

- `SHARDED` and `LOCAL` values are `ShardedTensor`s. That class is deprecated too: using it prints "Please use DTensor instead and we are deprecating ShardedTensor."
- The last line of the output is the warning the context manager itself raises.

> [!WARNING]
> The default `model.state_dict()` builds the **full** model on **every** rank. On a model that only fits because of FSDP, that is an out-of-memory error at checkpoint time. `FullStateDictConfig(offload_to_cpu=True, rank0_only=True)` limits it to rank 0 and CPU memory (from the docs, not run here).

---

## Checkpoints

The switch above is deprecated. The current way is the same as for FSDP2: `get_state_dict` / `set_state_dict` with `torch.distributed.checkpoint`, explained on the [FSDP2 checkpointing page](../05-fsdp2/03-checkpointing.md). They work on an FSDP1 model too.

```python
model = wrapped_net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
train(model, optimizer, range(5))
dcp.save({"app": AppState(model, optimizer)}, checkpoint_id="checkpoint_fsdp1/step_5")

new_model = wrapped_net(seed=123)
new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
dcp.load({"app": AppState(new_model, new_optimizer)}, checkpoint_id="checkpoint_fsdp1/step_5")

a, b = fingerprint(model), fingerprint(new_model)
loss_a, loss_b = train(model, optimizer, [5]), train(new_model, new_optimizer, [5])
if rank == 0:
    show("files:", sorted(os.listdir("checkpoint_fsdp1/step_5")))
    show("fingerprint | saved:", a, "| loaded:", b, "| loss of the next step | saved:", round(loss_a, 6), "| loaded:", round(loss_b, 6))
# [rank 0] files: ['.metadata', '__0_0.distcp', '__1_0.distcp', '__2_0.distcp', '__3_0.distcp']
# [rank 0] fingerprint | saved: -0.5991 | loaded: -0.5991 | loss of the next step | saved: 0.902325 | loaded: 0.902325
```

- Fingerprint and next-step loss match after loading, so the weights and the optimizer state both came back.
- They are also the numbers on the [FSDP2 checkpointing page](../05-fsdp2/03-checkpointing.md#save-and-load-with-dcp). The two implementations trained the model identically.
- The saved names are the original ones (`blocks.0.fc1.weight`), not the flat parameters. That is what makes the checkpoint [loadable by FSDP2](./03-fsdp1-vs-fsdp2.md#moving-a-model-over).

---

## `use_orig_params`

It decides **which parameters the wrapped model shows** to you and to the optimizer.

| | `use_orig_params=False` (the default) | `use_orig_params=True` |
|---|---|---|
| `model.named_parameters()` | one `_flat_param` per unit | the original parameters, under their names (behind the wrapper prefixes) |
| What they are | the unit's flat parameter: this rank's 1D chunk | the same objects as before wrapping. Their data is a view into the flat parameter: this rank's part of it, 1D, possibly empty |
| The optimizer sees | one tensor per unit, weights and biases and norms mixed | every parameter by itself |
| Per-parameter settings (no weight decay on biases, layer-wise learning rates) | not possible inside a unit | work as usual |
| An optimizer created **before** wrapping | holds parameters the model no longer uses | still valid: the parameter objects are kept |
| `torch.compile` | not supported | required (from the docstring) |

**What happens with `False`.** Wrapping removes the original parameters from the module and registers the flat parameter in their place. `named_parameters()` then lists one entry per unit, called `..._flat_param`, and nothing else. During forward FSDP puts the weights back as plain tensors (views into the gathered flat parameter), which is why the model still computes. But they are not parameters, so nothing that walks `named_parameters()` finds them.

**Why `True` exists: the optimizer.** With one flat parameter per unit, the optimizer applies the same weight decay and learning rate to everything inside the unit. The usual recipe "no weight decay on biases and norm weights" cannot be written. With `True` the original parameters are there again and parameter groups work:

```python
model = wrapped_net(use_orig_params=True)


def is_matrix(name):
    return name.endswith("weight") and "norm" not in name


decay = [p for name, p in model.named_parameters() if is_matrix(name)]
no_decay = [p for name, p in model.named_parameters() if not is_matrix(name)]
optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3)
```

**The catch: the shapes.** The names are back, the tensors are not:

```python
model = wrapped_net(use_orig_params=True)
if rank == 0:
    for name, param in list(model.named_parameters())[:5]:
        show(f"{name:62s} {tuple(param.shape)}")
# [rank 0] _fsdp_wrapped_module.embed.weight                              (401,)
# [rank 0] _fsdp_wrapped_module.embed.bias                                (0,)
# [rank 0] _fsdp_wrapped_module.blocks.0._fsdp_wrapped_module.norm.weight (64,)
# [rank 0] _fsdp_wrapped_module.blocks.0._fsdp_wrapped_module.norm.bias   (64,)
# [rank 0] _fsdp_wrapped_module.blocks.0._fsdp_wrapped_module.fc1.weight  (8176,)
```

- **Every parameter is 1D and holds only this rank's part.** `embed.weight` is `(401,)`, not `(64, 20)`: the root unit's chunk on rank 0 is 401 numbers long and lies entirely inside `embed.weight`.
- **A parameter can be empty on a rank**: `embed.bias` is `(0,)` here, because none of it fell into rank 0's chunk. From the docstring: "An original parameter may have all, some, or none of its data present for a given rank."
- **So do not read weights from them.** They are handles for the optimizer. To look at real weights, use [`summon_full_params`](./01-how-it-works.md#seeing-the-real-weights).
- **Optimizers that only do element-wise maths are fine** (SGD, Adam, AdamW): a 1D slice updates like any tensor. An optimizer that uses a parameter's shape (per-layer norms as in LARS or LAMB, for example) sees the wrong shape. That follows from the shapes above. It was not tried here.

Which one legacy code uses: plain PyTorch code usually leaves the default (`False`) and creates the optimizer from `model.parameters()` after wrapping. [Lightning](#lightning) sets `True` unless told otherwise.

---

## Lightning

`strategy="fsdp"` in Lightning is **FSDP1**: `FSDPStrategy` wraps your `LightningModule` in `FullyShardedDataParallel`. (FSDP2 is a different strategy, [`ModelParallelStrategy`](../05-fsdp2/02-usage.md#lightning).) Everything here is from the Lightning 2.6 source, `lightning/pytorch/strategies/fsdp.py`. Lightning was not run for these notes.

```python
import lightning as L
from lightning.pytorch.strategies import FSDPStrategy

trainer = L.Trainer(
    accelerator="gpu", devices=4,
    strategy=FSDPStrategy(
        auto_wrap_policy={Block},                 # a set of classes: turned into ModuleWrapPolicy({Block})
        sharding_strategy="FULL_SHARD",
        state_dict_type="full",                   # or "sharded"
    ),
)
```

What the strategy does, in the order it happens:

```text
trainer.fit(lit_model)
  setup_environment        init_process_group, one process per GPU
  configure_model()        your hook, called inside enable_wrap(wrapper_cls=FSDP, <the strategy's arguments>)
                             -> any wrap(layer) in it becomes an FSDP unit right there
  _setup_model             if nothing is wrapped yet:
                               model = FSDP(lit_model, cpu_offload, mixed_precision, sharding_strategy,
                                            device_id=<this rank's GPU>, **kwargs)        # with your auto_wrap_policy
                           if you already wrapped (wrap() or FSDP(...) in configure_model):
                               the model is left as it is, and auto_wrap_policy is dropped with a warning
  setup_optimizers         configure_optimizers(), AFTER the model is wrapped
```

| In plain PyTorch | In Lightning |
|---|---|
| `FSDP(model, auto_wrap_policy=ModuleWrapPolicy({Block}))` | `FSDPStrategy(auto_wrap_policy={Block})`. A policy object or callable is passed through unchanged |
| `sharding_strategy=ShardingStrategy.FULL_SHARD` | `sharding_strategy="FULL_SHARD"` (a string or the enum) |
| `mixed_precision=MixedPrecision(...)` | `mixed_precision=...`, or built from `Trainer(precision=...)`: `"bf16-mixed"` and `"bf16-true"` give `param_dtype = reduce_dtype = buffer_dtype = bfloat16`, the `"16-..."` ones `float16` |
| `cpu_offload=CPUOffload(offload_params=True)` | `cpu_offload=True` |
| `device_id=...` | set for you: this rank's GPU |
| `use_orig_params` (default `False`) | **default `True`** |
| any other `FSDP(...)` argument | `FSDPStrategy(..., **kwargs)` |
| `wrap(...)` inside `with enable_wrap(...)` | `wrap(...)` inside `configure_model()` |
| optimizer after wrapping | `configure_optimizers()` runs after wrapping |
| `HYBRID_SHARD` with a 2D mesh | `device_mesh=(replicas, shards)` |
| activation checkpointing per block | `activation_checkpointing_policy={Block}`: applied **after** wrapping |
| `model.state_dict()` in the full or the sharded format | `state_dict_type="full"` or `"sharded"` |

**Why Lightning sets `use_orig_params=True`.** The comment in the source: it "avoids the need for user to reference params in `configure_optimizers` via `self.trainer.model.parameters()` and enables support for multiple parameter groups". The wrapped model is `trainer.model`, not `self`. In `configure_optimizers` people write `self.parameters()`:

| | `self.parameters()` in `configure_optimizers` |
|---|---|
| `use_orig_params=True` (Lightning's default) | works: the original parameters are still the model's parameters |
| `use_orig_params=False` | the optimizer gets no flat parameter. Lightning checks for that and raises: "The optimizer does not seem to reference any FSDP parameters. HINT: ... `self.trainer.model.parameters()`" |

**Two ways to wrap**, and how to recognise them in existing code:

```python
class LitNet(L.LightningModule):          # way 1: build in __init__, the strategy wraps with auto_wrap_policy
    def __init__(self):
        super().__init__()
        self.model = Net()


class LitNetSharded(L.LightningModule):   # way 2: build and mark the layers yourself
    def __init__(self):
        super().__init__()
        self.model = None

    def configure_model(self):            # older code calls this hook configure_sharded_model
        if self.model is not None:
            return
        self.model = Net()
        self.model.blocks = nn.ModuleList(wrap(block) for block in self.model.blocks)
```

- **Way 1** is the common one. The whole model exists on CPU in every process before it is wrapped.
- **Way 2** shards each layer as it is created, which is the reason `configure_model` exists. `configure_sharded_model` is its old name: deprecated, and when it is overridden Lightning assumes you wrapped everything and does **not** wrap the root.

**Checkpoints** (`state_dict_type`):

| | `"full"` (the default) | `"sharded"` |
|---|---|---|
| What is saved | one normal `.ckpt` file, written by rank 0 | a **folder**: one shard file per rank (written with `torch.distributed.checkpoint`) plus `meta.pt` |
| How | `FULL_STATE_DICT` with `rank0_only=True, offload_to_cpu=True`: the weights are gathered, and only rank 0 keeps them, in CPU memory | `SHARDED_STATE_DICT`: each rank saves its own shards |
| Loads without FSDP | yes: an ordinary checkpoint | no |
| Cost | rank 0 needs CPU memory for the whole model | none of that, but [it still gathers](./03-fsdp1-vs-fsdp2.md#state-dicts-why-fsdp2-needs-no-communication) to build the shards |

- **Optimizer state** goes through `FSDP.optim_state_dict` when saving and `FSDP.optim_state_dict_to_load` when loading. They translate between the optimizer's own state (keyed by position, holding flat chunks) and a state keyed by parameter name.
- **Loading is done by the strategy itself** in `load_checkpoint`, for both formats. That is why its `load_model_state_dict` and `load_optimizer_state_dict` are empty.

Smaller things the strategy does that explain lines you will meet:

- **`model_to_device` does nothing.** FSDP moves the model itself, through `device_id`.
- **torchmetrics are moved by hand**, because FSDP only moves modules that have parameters.
- **`HYBRID_SHARD` needs one of `auto_wrap_policy`, `process_group` or `device_mesh`**, or the constructor raises.
- **Optimizers are thrown away and rebuilt** whenever the model is wrapped again (fit, then validate): the old ones point at parameters of the old wrapper.

---

## Gotchas

- **Create the optimizer after wrapping.** Wrapping replaces the parameters by flat ones. An optimizer made before holds the old tensors, and its steps change nothing:

  ```python
  torch.manual_seed(0)
  net = Net().to(device)
  optimizer = torch.optim.SGD(net.parameters(), lr=1.0)  # WRONG: created before wrapping
  model = FSDP(net, auto_wrap_policy=ModuleWrapPolicy({Block}))

  probe = torch.ones(1, 20, device=device)
  x, y = make_batch(0)
  with torch.no_grad():
      before = model(probe).sum().item()
  F.cross_entropy(model(x), y).backward()
  optimizer.step()  # no error
  with torch.no_grad():
      after_wrong = model(probe).sum().item()

  optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # RIGHT: created after
  optimizer.step()
  with torch.no_grad():
      after_right = model(probe).sum().item()

  if rank == 0:
      show("optimizer made before wrapping: model changed =", before != after_wrong, "| made after: model changed =", before != after_right)
  # [rank 0] optimizer made before wrapping: model changed = False | made after: model changed = True
  ```

- **Paths into the model change.** `model.blocks[0]` becomes `model.module.blocks[0].module`.
- **Use `model.clip_grad_norm_`**, not the function from `torch.nn.utils`. See [above](#gradient-clipping).
- **`model.state_dict()` gathers the full model on every rank** by default. See [state dicts](#state-dicts).
- **`no_sync()` only on the root wrapper.** On an inner one it raises.
- **Do not run a wrapped submodule's inner module by itself.** Its weights are sharded and nothing gathers them (from the docstring).
- **Do not keep references to weights across steps.** During forward and backward the weights are fresh views each time. A saved reference points at an old one (from the docstring).
- **It needs a GPU.** See [How It Works](./01-how-it-works.md#it-needs-a-gpu).

Next: [FSDP1 vs FSDP2](./03-fsdp1-vs-fsdp2.md).
