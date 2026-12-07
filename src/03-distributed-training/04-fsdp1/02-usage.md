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

`auto_wrap_policy` decides which submodules get a wrapper of their own, and so what the units are.

| `auto_wrap_policy` | Units |
|---|---|
| `None` (default) | only the root: the whole model is **one** unit, gathered at once. Rarely what you want. |
| `ModuleWrapPolicy({Block, ...})` | one unit per module of the listed classes, plus the root for the rest |
| `functools.partial(size_based_auto_wrap_policy, min_num_params=N)` | wraps subtrees once they hold at least `N` parameters |
| your own callable | `policy(module, recurse, nonwrapped_numel) -> bool` |

You can also wrap by hand, bottom-up: replace each block with `FSDP(block)` and then wrap the root. That is what the policy does for you.

The constructor arguments that matter most (all descriptions from the docstring):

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

With `use_orig_params=True` the model lists its original parameters again, so an optimizer can use different settings per parameter (no weight decay on biases, for example).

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

The names are the original ones, behind the wrapper prefixes. But look at the shapes on rank 0: `embed.weight` is `(401,)` and `embed.bias` is `(0,)`. The parameters are still 1D slices of the flat parameter. The root unit's piece on rank 0 is 401 numbers long and lies entirely inside `embed.weight`, so rank 0 has nothing of `embed.bias`.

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
