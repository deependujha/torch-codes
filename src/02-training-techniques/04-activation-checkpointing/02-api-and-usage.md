# API & Usage

The code for activation checkpointing: wrap a block in `checkpoint(...)` and its activations are recomputed during backward instead of being kept. Why that works is on the previous page, [How It Works](./01-how-it-works.md).

```python
from torch.utils.checkpoint import checkpoint

x = checkpoint(block, x, use_reentrant=False)  # instead of: x = block(x)
```

Choosing which ops inside a block to recompute is on the next page, [Selective Checkpointing & Offload](./03-selective-checkpointing-and-offload.md).

---

## Setup

Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro. Activation checkpointing only matters for a deep model, so this page adds one.

### A model with a switch

```python
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, checkpoint_sequential


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class DeepNet(nn.Module):
    def __init__(self, dim=256, depth=12, use_checkpoint=False):
        super().__init__()
        self.stem = nn.Linear(20, dim)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.head = nn.Linear(dim, 2)
        self.use_checkpoint = use_checkpoint

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.head(x)


torch.manual_seed(0)
deep = DeepNet().to(device)
xb = torch.randn(4096, 20, device=device)
yb = (xb.sum(dim=1) > 0).long()
```

- **Checkpoint per block.** The block is the natural unit: its input is small (`batch x dim`), and its inside is where the big tensors are (`batch x 4*dim`, twice).
- **`self.training` in the condition.** Checkpointing only helps when there is a backward pass. In `eval()` the plain call is used.
- **`use_reentrant=False`** always. See [the two implementations](#use_reentrant-the-two-implementations).

### See the saving

A small helper that adds up the tensors autograd saves for backward during a forward pass. It uses `saved_tensors_hooks`, a hook that is called once for every tensor autograd saves. It runs anywhere, no GPU needed.

```python
def saved_mb(model, fn):
    """Run fn() and return (output, MB of tensors autograd saved for backward). Weights are not counted."""
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        if s.data_ptr() not in params:
            seen[s.data_ptr()] = s.nbytes()  # keyed by storage, so a tensor saved twice is counted once
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(seen.values()) / 2**20


grads = {}
for flag in (False, True):
    deep.use_checkpoint = flag
    deep.zero_grad()
    loss, mb = saved_mb(deep, lambda: loss_fn(deep(xb), yb))
    loss.backward()
    grads[flag] = [p.grad.clone() for p in deep.parameters()]
    print(f"use_checkpoint={flag}: loss {loss.item():.4f}, saved {mb:.1f} MB")
# use_checkpoint=False: loss 0.6359, saved 484.8 MB
# use_checkpoint=True: loss 0.6359, saved 52.4 MB

print(all(torch.equal(a, b) for a, b in zip(grads[False], grads[True])))  # True   the gradients are identical
```

`52.4 MB` is the 12 block inputs (4 MB each) plus the little that `stem` and `head` save.

> [!NOTE]
> `saved_mb` shows what is kept **at the end of the forward pass**. The real peak comes during backward and is one block higher (see [What it costs](./01-how-it-works.md#what-it-costs)).

On a GPU, measure the real peak instead (needs a GPU, not run here):

```python
torch.cuda.reset_peak_memory_stats()
loss = loss_fn(deep(xb), yb)
loss.backward()
print(torch.cuda.max_memory_allocated() / 2**20, "MB")
```

### Training loop

Nothing changes in the loop. Checkpointing lives inside the model's `forward`.

```python
deep.use_checkpoint = True
deep_optimizer = torch.optim.AdamW(deep.parameters(), lr=1e-3)

deep.train()
for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    deep_optimizer.zero_grad()
    loss = loss_fn(deep(x), y)
    loss.backward()  # each block's forward runs a second time in here
    deep_optimizer.step()
```

---

## The API

### `checkpoint`

```python
out = checkpoint(function, *args, use_reentrant=False, **kwargs)
```

Runs `function(*args, **kwargs)` and returns its output. The tensors in `args` are kept, everything computed inside `function` is recomputed during backward.

| Argument | Default | Meaning |
|---|---|---|
| `function` | | Any callable: a module, a method, a lambda. Leave it out to get a decorator. |
| `*args`, `**kwargs` | | Passed to `function`. These are the tensors that stay in memory. |
| `use_reentrant` | `None` | **Always pass `False`.** Leaving it out warns today and will raise in a future release. |
| `preserve_rng_state` | `True` | Save the random state before the forward and restore it for the recomputation, so dropout draws the same mask. |
| `context_fn` | no-op | Returns two context managers: one for the forward, one for the recomputation. This is how [selective checkpointing](./03-selective-checkpointing-and-offload.md) plugs in. |
| `determinism_check` | `"default"` | Compare shape, dtype and device of the recomputed tensors with the original ones. `"none"` turns it off. |
| `debug` | `False` | On a failed check, also print the ops that ran in the forward and in the recomputation. |
| `early_stop` | `True` | Stop the recomputation as soon as every needed tensor is back. |
| `respect_saved_tensors_hooks` | `None` | Only for selective checkpointing with offload, see the [next page](./03-selective-checkpointing-and-offload.md#save_on_cpu). |

Everything from `context_fn` down only works with `use_reentrant=False`.

Keyword arguments and the decorator form:

```python
block = deep.blocks[0]
h = torch.randn(8, 256, device=device)


def scaled_block(x, scale=1.0):
    return block(x) * scale


out = checkpoint(scaled_block, h, scale=2.0, use_reentrant=False)  # kwargs go to the function

# configure once, call many times
ckpt_block = checkpoint(use_reentrant=False, preserve_rng_state=False)(scaled_block)
out = ckpt_block(h, scale=2.0)


# or as a decorator
@checkpoint(use_reentrant=False)
def block_fn(x):
    return block(x)


print(block_fn(h).shape)  # torch.Size([8, 256])
```

### `use_reentrant`: the two implementations

| | `use_reentrant=False` (use this) | `use_reentrant=True` (legacy) |
|---|---|---|
| Forward | records the graph as usual, but does not keep the saved tensors | runs under `torch.no_grad()` |
| Recomputation | stops early when it has what it needs | always the whole function |
| Input without `requires_grad` | works | **no gradients at all** for the block's weights |
| Keyword arguments | yes | no (`ValueError`) |
| `torch.autograd.grad`, `backward(inputs=...)` | yes | no, only plain `backward()` |
| Tensors inside lists / dicts / objects | tracked | ignored |
| `detach()` / `no_grad` inside the function | fine | error in backward |
| `context_fn`, `determinism_check`, `debug` | yes | no |

The third row is the classic trap. The first block of a model usually gets the raw input, which does not require grad. With the reentrant version the block's output then has no `grad_fn`, and its weights never get a gradient:

```python
import warnings

blk = Block(8)
inp = torch.randn(2, 8)  # raw input: requires_grad=False

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = checkpoint(blk, inp, use_reentrant=True)
print(caught[0].message)  # None of the inputs have requires_grad=True. Gradients will be None
print(out.requires_grad)  # False   the block is cut out of the graph

out = checkpoint(blk, inp, use_reentrant=False)
out.sum().backward()
print(blk.fc1.weight.grad is None)  # False   the weights get their gradient
```

There is no reason to use `use_reentrant=True` in new code.

### `checkpoint_sequential`

A shortcut for a model that is a plain chain of modules: it cuts the chain into chunks and calls `checkpoint` on each chunk for you.

```python
out = checkpoint_sequential(functions, segments, input, use_reentrant=False)
```

| Argument | Meaning |
|---|---|
| `functions` | an `nn.Sequential`, or a list of modules / functions that run one after another |
| `segments` | **how many chunks** to cut the chain into (not the size of a chunk) |
| `input` | the tensor fed to the first one |
| `preserve_rng_state` | same as in `checkpoint`, default `True` |

"Segment" and "chunk" mean the same thing here. The docs use both words.

#### What `segments` does

The whole function is a few lines. Simplified from the [source](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/checkpoint.py#L701):

```python
functions = list(functions.children())      # if an nn.Sequential was passed
segment_size = len(functions) // segments   # integer division

end = -1
for start in range(0, segment_size * (segments - 1), segment_size):
    end = start + segment_size - 1
    input = checkpoint(run(start, end), input)  # a chunk of segment_size layers: only its input is kept
return run(end + 1, len(functions) - 1)(input)  # the last chunk: a normal call, everything is kept
```

Three rules follow from it:

1. **Chunk size is `number of layers // segments`.**
2. **The first `segments - 1` chunks are checkpointed. The last chunk is not.** Its backward runs right after the forward ends, so it runs normally and keeps all its activations.
3. **Leftover layers go into the last chunk.** 6 layers with `segments=4` gives chunk size 1: three checkpointed chunks of one layer, and the last chunk gets the other three.

Take 6 layers, `L0` to `L5`, where `a0` to `a5` are their inputs. A filled dot is a tensor that stays in memory after the forward pass:

<img src="images/checkpoint_sequential_segments.svg" alt="Five rows, one per value of segments, each showing six layers L0 to L5 in a chain. segments=1: one normal chunk, all 6 inputs kept. segments=2: L0 to L2 checkpointed, L3 to L5 normal, 4 inputs kept. segments=3: two checkpointed chunks of two layers and a normal chunk of two, 4 kept. segments=4: three checkpointed chunks of one layer and a normal chunk of three, 6 kept. segments=6: five checkpointed chunks of one layer and a normal chunk of one, 6 kept." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The "kept" counts are measured by the snippet below.*

The same thing in code. Each layer here is one `nn.Linear`, which saves exactly one activation: its input.

```python
torch.manual_seed(0)
six = nn.Sequential(*[nn.Linear(64, 64) for _ in range(6)])
six_in = torch.randn(32, 64)
six_params = {p.untyped_storage().data_ptr() for p in six.parameters()}

for segments in (1, 2, 3, 4, 6):
    kept = set()
    rerun = []
    hooks = [layer.register_forward_pre_hook(lambda m, a, i=i: rerun.append(f"L{i}")) for i, layer in enumerate(six)]

    def pack(t):
        if t.untyped_storage().data_ptr() not in six_params:
            kept.add(t.untyped_storage().data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = checkpoint_sequential(six, segments, six_in, use_reentrant=False)
    rerun.clear()  # only record what is entered again during backward
    out.sum().backward()
    print(f"segments={segments}: kept {len(kept)}, entered again in backward: {rerun}")
    for hook in hooks:
        hook.remove()
# segments=1: kept 6, entered again in backward: []
# segments=2: kept 4, entered again in backward: ['L0', 'L1', 'L2']
# segments=3: kept 4, entered again in backward: ['L2', 'L3', 'L0', 'L1']
# segments=4: kept 6, entered again in backward: ['L2', 'L1', 'L0']
# segments=6: kept 6, entered again in backward: ['L4', 'L3', 'L2', 'L1', 'L0']
```

Reading each case:

| `segments` | Chunks | What happens |
|---|---|---|
| 1 | `[L0-L5]` normal | **Checkpointing is off.** The only chunk is the last one. |
| 2 | `[L0-L2]` checkpointed, `[L3-L5]` normal | `a1` and `a2` are dropped. In backward, `L0-L2` run again from `a0`, which brings `a1` and `a2` back for a moment. |
| 3 | `[L0-L1]`, `[L2-L3]` checkpointed, `[L4-L5]` normal | Same number kept as `segments=2`, but each recomputed chunk is smaller (2 layers, not 3), so the peak during backward is lower. One more layer is run again. |
| 4 | `[L0]`, `[L1]`, `[L2]` checkpointed, `[L3-L5]` normal | **Nothing saved.** A chunk of one `Linear` keeps its input, and that is the only thing the `Linear` would have kept anyway. Three layers run again for no gain. |
| 6 | `[L0]` ... `[L4]` checkpointed, `[L5]` normal | Same: nothing saved, five layers run again. |
| 12 | | `ValueError: range() arg 3 must not be zero`. Chunk size is `6 // 12 = 0`. `segments` is not clamped to the number of layers. |

The backward order is visible in the `segments=3` row: the chunk nearest the loss (`L2`, `L3`) is recomputed first, then `L0`, `L1`.

> [!NOTE]
> A checkpointed chunk only helps when it saves more **inside** than its one input. A single `Linear` saves nothing inside. A real block (norm, two `Linear`s, an activation) saves several big tensors, so there a chunk of one block is already a big win. That is the next example.

#### On a real model

The 12 blocks of `DeepNet`. Each block saves about 40 MB inside and its input is 4 MB:

```python
seq = nn.Sequential(*deep.blocks)
h0 = deep.stem(xb).detach()

for segments in (1, 2, 4, 12):
    out, mb = saved_mb(deep, lambda: checkpoint_sequential(seq, segments, h0, use_reentrant=False).sum())
    print(f"segments={segments}: saved {mb:.1f} MB")
# segments=1: saved 480.4 MB
# segments=2: saved 244.2 MB
# segments=4: saved 132.1 MB
# segments=12: saved 84.0 MB
```

- **`segments=2`**: one checkpointed chunk of 6 blocks (4 MB kept) plus a normal chunk of 6 blocks (240 MB).
- **`segments=12`**: 11 block inputs (44 MB) plus the last block, which runs normally and keeps its whole 40 MB. Calling `checkpoint` on every block yourself, as `DeepNet` does, has no such exception and saved 52.4 MB.

#### How many segments?

Two things pull in opposite directions. More chunks means more kept inputs. Fewer chunks means bigger chunks, and a whole chunk's activations come back at once during backward. With \\( N \\) layers, \\( k \\) chunks, \\( A \\) bytes saved inside a layer and \\( a \\) bytes for a chunk input:

\\[ \text{peak} \approx k \cdot a + \frac{N}{k} \cdot A \qquad \text{smallest at} \quad k = \sqrt{N \cdot A / a} \\]

- When the kept tensor is as big as what a layer saves (\\( A = a \\), like the 6 `Linear`s above), this is the well-known \\( \sqrt{N} \\) rule.
- In transformer-like blocks \\( A \\) is many times \\( a \\) (10 times in `DeepNet`), so the best \\( k \\) is close to \\( N \\): one chunk per block.

#### Things to watch

- **`segments=1` silently does nothing.**
- **What counts as a layer** is each direct child of the `nn.Sequential` (or each item of the list). If your block is one custom module with 6 `Linear`s inside, it counts as **one** function. To cut inside it, pass a list of the inner layers.
- **`segments` larger than the number of layers raises.** Check `len(functions)` first.
- **The last chunk is never checkpointed**, and it absorbs the leftover layers, so it can be the biggest one. For full control, loop over the blocks and call `checkpoint` yourself.
- **The docs describe `preserve_rng_state` backwards.** "Omit stashing and restoring the RNG state" is what happens when it is `False`. The default `True` keeps the random state, which is what you want with dropout.

### Early stop

The recomputation only has to bring back the tensors that backward needs. Once the last of them is back, the rest of the function is skipped. In `Block`, nothing after `fc2`'s input is needed (`fc2`'s output is only added to `x`, and an add saves nothing), so the second matmul is never run again:

```python
log = []
blk = Block(8)
hooks = [
    blk.fc1.register_forward_hook(lambda *_: log.append("fc1")),
    blk.fc2.register_forward_hook(lambda *_: log.append("fc2")),
    blk.register_forward_hook(lambda *_: log.append("block done")),
]

out = checkpoint(blk, inp, use_reentrant=False)
log.append("| backward:")
out.sum().backward()
print(log)  # ['fc1', 'fc2', 'block done', '| backward:', 'fc1']

log.clear()
out = checkpoint(blk, inp, use_reentrant=False, early_stop=False)
log.append("| backward:")
out.sum().backward()
print(log)  # ['fc1', 'fc2', 'block done', '| backward:', 'fc1', 'fc2', 'block done']

for hook in hooks:
    hook.remove()
```

This is why the measured slowdown (1.15x) is below the "one extra forward" estimate. Turn it off for a region of code with the context manager `torch.utils.checkpoint.set_checkpoint_early_stop(False)`. It only has to be active during the forward.

### Debugging a failed recomputation

If the recomputation does not produce the same tensors as the forward, non-reentrant checkpoint raises a `CheckpointError`. It compares **shape, dtype and device only**, not values.

```python
from torch.utils.checkpoint import CheckpointError

first_call = True


def not_deterministic(x):
    global first_call
    if not first_call:
        x = x[:1]  # behaves differently the second time
    first_call = False
    return torch.relu(blk.fc1(x))


try:
    checkpoint(not_deterministic, inp, use_reentrant=False).sum().backward()
except CheckpointError as e:
    print("\n".join(str(e).splitlines()[:4]))
# torch.utils.checkpoint: Recomputed values for the following tensors have different metadata than during the forward pass.
# tensor at position 0:
# saved metadata: {'shape': torch.Size([2, 8]), 'dtype': torch.float32, 'device': device(type='cpu')}
# recomputed metadata: {'shape': torch.Size([1, 8]), 'dtype': torch.float32, 'device': device(type='cpu')}
```

Pass `debug=True` (or wrap the code in `torch.utils.checkpoint.set_checkpoint_debug_enabled(True)`) to get the list of ops from both runs with their stack traces. It is slow and very long, so only use it to find a bug.

---

## Using it well

**Before reaching for it.** Checkpointing costs time. These reduce memory for free or make things faster, so do them first:

1. [Mixed precision](../01-mixed-precision.md): halves activation memory and speeds up the step.
2. A smaller batch with gradient accumulation, if a large batch per step is not required.

Use checkpointing when the model still does not fit, or when a longer sequence or bigger batch is worth more than the lost speed. All of these stack: bf16 plus checkpointing is the normal setup for large models.

**Where to put the checkpoints.**

- **At block boundaries.** A good cut is where the tensor flowing through is small and the work between two cuts creates big tensors. In a transformer that is exactly the residual stream between blocks.
- **Each checkpointed region is recomputed as one piece.** One `checkpoint` around the whole model saves nothing: the whole model's activations come back at once during backward. Many small regions keep the peak low.
- **Never checkpoint just one op.** The input you keep is as big as the output you avoid keeping.
- **Wrap everything that is expensive in memory**, not only the blocks: a big embedding projection or an output head over a large vocabulary can hold more than a block.

**How much to checkpoint.** It is a dial, not a switch.

| Setting | Memory | Time | When |
|---|---|---|---|
| Nothing | highest | fastest | it fits |
| Every k-th block | in between | in between | you need a bit of headroom |
| Every block | low | about one extra forward | the usual choice for big models |
| Every block + choose ops to keep | in between | recovers part of the time | [next page](./03-selective-checkpointing-and-offload.md) |
| Every block + inputs moved to CPU | lowest | depends on the copy speed | [next page](./03-selective-checkpointing-and-offload.md#moving-activations-to-cpu) |

Every k-th block, for a model that stores its blocks in a list:

```python
def forward_every_k(model, x, k=2):
    x = model.stem(x)
    for i, block in enumerate(model.blocks):
        x = checkpoint(block, x, use_reentrant=False) if i % k == 0 else block(x)
    return model.head(x)


out, mb = saved_mb(deep, lambda: forward_every_k(deep, xb).sum())
print(f"{mb:.1f} MB")  # 268.5 MB
```

**Spend the saved memory.** The point is rarely "use less memory". It is "fit a bigger batch or a longer sequence in the same memory". If that makes the hardware busier (bigger matmuls, less time waiting on data or on communication), the throughput in samples per second can go **up** even though each step does more work. This is how the large runs on the [next page](./03-selective-checkpointing-and-offload.md#how-it-is-used-in-practice) use it.

**Libraries.** Most model libraries have a switch that does what `DeepNet.use_checkpoint` does. In Hugging Face Transformers it is `model.gradient_checkpointing_enable()` (not run here).

---

## Gotchas

- **The function runs twice, so side effects happen twice.** Counters, logging, appending to a list, statistics you accumulate in `forward`. Keep such code outside the checkpointed function.

  ```python
  calls = 0


  def counted(x):
      global calls
      calls += 1
      return torch.relu(blk.fc1(x))


  checkpoint(counted, inp, use_reentrant=False).sum().backward()
  print(calls)  # 2
  ```

- **BatchNorm updates its running statistics twice per step.** The recomputation is a real forward pass in train mode. `num_batches_tracked` counts 2 for one step, and the running mean moves twice as far.

  ```python
  torch.manual_seed(0)
  data = torch.randn(16, 8) + 3

  bn = nn.BatchNorm1d(8)
  bn(data).sum().backward()
  print(bn.num_batches_tracked.item(), round(bn.running_mean[0].item(), 4))  # 1 0.2705

  bn = nn.BatchNorm1d(8)
  checkpoint(bn, data, use_reentrant=False).sum().backward()
  print(bn.num_batches_tracked.item(), round(bn.running_mean[0].item(), 4))  # 2 0.5139
  ```

  Models that use LayerNorm or RMSNorm (transformers) are not affected. With BatchNorm, keep it outside the checkpointed region or lower its `momentum`.

- **Dropout is safe only because of `preserve_rng_state=True`.** The recomputation must draw the same mask as the forward. With `preserve_rng_state=False` it draws a new one and the gradients are wrong, with no error (the shapes still match):

  ```python
  drop_block = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 8))


  def first_layer_grad(mode):
      drop_block.zero_grad()
      torch.manual_seed(1)
      if mode == "plain":
          out = drop_block(inp)
      else:
          out = checkpoint(drop_block, inp, use_reentrant=False, preserve_rng_state=(mode == "preserve"))
      out.sum().backward()
      return drop_block[0].weight.grad.clone()


  plain = first_layer_grad("plain")
  print(torch.equal(plain, first_layer_grad("preserve")))     # True
  print(torch.equal(plain, first_layer_grad("no preserve")))  # False   silently wrong
  ```

  Only set `preserve_rng_state=False` when nothing inside the function is random. It then skips saving and restoring the random state, a small speedup.

- **Anything that differs between the two runs gives wrong gradients silently.** The check only compares shape, dtype and device. A global that changed, a value read from outside, a random choice not driven by the torch RNG: the values differ, the check passes.
- **Forward hooks on the checkpointed module do not fire during recomputation** when early stop cuts the function short (see the [early stop](#early-stop) example: no second `'block done'`). Forward pre-hooks do fire twice.
- **A second `backward()` on the same graph recomputes again.** With `retain_graph=True` every backward call reruns the forward of each checkpointed region.
- **Autocast is handled.** Backward runs outside the `autocast` block, but `checkpoint` remembers the autocast state of the forward and uses it again for the recomputation (checked on CPU with bf16: both runs produce `bfloat16`).
- **`torch.no_grad()` and `eval()`**: under `no_grad` a checkpointed call is just a normal call. Nothing is saved, nothing is recomputed. The `self.training` test in the model only avoids the small bookkeeping cost.
- **It does not reduce weight, gradient or optimizer memory.** Only activations. If the model's parameters alone do not fit, checkpointing will not help.
- **Under `torch.compile`, `preserve_rng_state=False` is ignored**: the random state is always preserved (from the PyTorch docs, not run here).
- **Random ops on more than one device type.** The random state is saved for the CPU and one other device type only. Random ops on a third kind of device inside the function are not reproduced (from the PyTorch docs).

---

## References

- [`torch.utils.checkpoint` documentation (2.15)](https://docs.pytorch.org/docs/2.15/checkpoint.html)
- [`checkpoint_sequential` source (2.15)](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/checkpoint.py#L701)
