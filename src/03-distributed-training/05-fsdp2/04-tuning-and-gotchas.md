# Tuning & Gotchas

The defaults free memory as aggressively as possible. Every knob on this page gives some of that memory back in exchange for less communication, or changes which ranks communicate.

```python
fully_shard(block, mesh=mesh, reshard_after_forward=False)  # keep the weights for backward: one all_gather less
```

Uses the [setup](./02-usage.md#setup-for-these-pages) from the usage page. Outputs: 4x Tesla T4 (`nccl`), torch 2.15.

---

## Setup for this page

A helper that runs one training step and counts the collectives FSDP issues.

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

---

## `reshard_after_forward`

To run a group, FSDP gathers its full weights (**unshard**). To **reshard** is to free those full weights again, so that only the rank's own piece is left. `reshard_after_forward` decides what happens to a group's full weights when its forward is done: free them right away and gather them a second time for backward, or keep them until backward has used them.

```python
fully_shard(block, mesh=mesh, reshard_after_forward=False)  # keep this block's weights until its backward is done
```

It is the main knob for trading memory against communication.

### The values

| `reshard_after_forward` | After the group's forward | In backward | Default for |
|---|---|---|---|
| `True` | the full weights are freed | gathered again, used, freed | every group but the root |
| `False` | the full weights stay in memory | used without a gather, then freed | the root group |
| an `int` | freed only partly: pieces over a smaller group of ranks are kept | gathered inside that smaller group | |
| `None` (the default) | `True` for every group, `False` for the root | | |

- **Backward needs the weights again.** The gradient of a layer's input is computed with the layer's weight, so every block's weights have to be there a second time. The only question is whether they waited in memory or are sent again.
- **In both cases the weights are freed after backward.** Between two steps every rank holds only its shards, whatever the setting.
- **The root is `False` by default** because backward usually starts with it: the root usually holds the output layer, which runs last in forward and first in backward. Freeing it would mean gathering it again at once.

### What changes in a step

Counting the collectives of one training step:

```python
default = sharded_net()
keep = sharded_net(reshard_after_forward=False)

torch.manual_seed(0)
one_group = Net().to(device)
fully_shard(one_group, mesh=mesh)  # only the root: the whole model is a single group

for name, model in [("default", default), ("reshard_after_forward=False", keep), ("root only", one_group)]:
    counts = collectives_in_one_step(model)
    if rank == 0:
        show(f"{name:28s} {counts}")
# [rank 0] default                      {'all_gather': 9, 'reduce_scatter': 5, 'all_reduce': 0}
# [rank 0] reshard_after_forward=False  {'all_gather': 5, 'reduce_scatter': 5, 'all_reduce': 0}
# [rank 0] root only                    {'all_gather': 1, 'reduce_scatter': 1, 'all_reduce': 0}
```

The model has 4 blocks and a root group, so 5 groups:

| Setting | `all_gather`s per step | Extra memory |
|---|---|---|
| default | 9: all 5 groups in forward, the 4 blocks again in backward | one group at a time |
| `reshard_after_forward=False` | 5: every group once | **all** weights are full between forward and backward |
| root only | 1 | the whole model, weights and gradients, at once |

The memory side, on the same model. A parameter that is gathered is a plain tensor, and a sharded one is a `DTensor`, so the share of the model a rank holds in full can be read off at any moment of the step:

```python
def full_share(model):
    """How much of the model's weights this rank holds in full (gathered) right now."""
    full = sum(p.numel() for p in model.parameters() if not isinstance(p, DTensor))
    return f"{100 * full / sum(p.numel() for p in model.parameters()):.0f}%"


def trace_one_step(model):
    rows, handles = [], []

    def watch(i, block):
        def in_forward(module, args, output):  # runs inside the block's forward
            rows.append((f"forward of block {i}", full_share(model)))

        def after_forward(module, args, output):  # the hook on the output runs when backward reaches the block
            output.register_hook(lambda grad: rows.append((f"backward of block {i}", full_share(model))))

        handles.extend([block.fc2.register_forward_hook(in_forward), block.register_forward_hook(after_forward)])

    for i, block in enumerate(model.blocks):
        watch(i, block)
    x, y = make_batch(0)
    loss = F.cross_entropy(model(x), y)
    rows.append(("forward done", full_share(model)))
    loss.backward()
    rows.append(("backward done", full_share(model)))
    for handle in handles:
        handle.remove()
    return rows


default = trace_one_step(sharded_net())
keep = trace_one_step(sharded_net(reshard_after_forward=False))

if rank == 0:
    show(f"{'full weights held':20s} {'default':>8s} {'False':>8s}")
    for (moment, a), (_, b) in zip(default, keep):
        show(f"{moment:20s} {a:>8s} {b:>8s}")
# [rank 0] full weights held     default    False
# [rank 0] forward of block 0        26%      26%
# [rank 0] forward of block 1        26%      51%
# [rank 0] forward of block 2        26%      75%
# [rank 0] forward of block 3        26%     100%
# [rank 0] forward done               1%     100%
# [rank 0] backward of block 3       26%     100%
# [rank 0] backward of block 2       26%      75%
# [rank 0] backward of block 1       26%      51%
# [rank 0] backward of block 0       26%      26%
# [rank 0] backward done              0%       0%
```

Each block is 25% of this model and the root group 1%.

- **Default: never more than one block** (plus the root). After forward only the root is left: 1%.
- **`False`: the weights pile up during forward.** When forward is done the rank holds the **whole model** in full, as a DDP rank does.
- **`False` frees them block by block in backward**, not all at the end: 100%, 75%, 51%, 26%. A block's weights go as soon as its backward is done.
- **Both end at 0%.** Nothing full is left for the optimizer step.

<img src="images/fsdp2_reshard_after_forward_memory.svg" alt="Two bar charts of the share of the model's weights one rank holds in full during a training step. With reshard_after_forward=True, the default, the bar is 26 percent during the forward of each of the 4 blocks, 1 percent when forward is done, 26 percent during the backward of each block, and 0 at the end. With reshard_after_forward=False the bars grow during forward, 26, 51, 75, 100 percent, stay at 100 percent when forward is done, and fall during backward, 100, 75, 51, 26 percent, to 0 at the end." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own chart of the numbers above.*

### Memory and time, measured

On a 403M-parameter model (1.50 GiB of weights, 12 blocks) with AdamW on 4 T4s, from the [benchmark in How It Works](./01-how-it-works.md#measured-memory-against-ddp):

| | Peak memory per GPU | Time per step |
|---|---|---|
| FSDP2, default | 1.96 GiB | 910 ms |
| FSDP2, `reshard_after_forward=False` | 2.84 GiB | 681 ms |
| DDP | 9.00 GiB | 693 ms |
| DDP, `gradient_as_bucket_view=True` | 7.50 GiB | 679 ms |

- **`False` costs 0.88 GiB more** than the default, and makes the step 25% faster: 12 fewer `all_gather`s per step, one per block.
- **Where 2.84 GiB comes from.** The peak is when backward starts: the rank's shards of the weights and of the two AdamW tensors (3 x 0.375 = 1.125 GiB), **all** the full weights (1.50 GiB), and the full gradient of the block in backward (0.125 GiB). That is 2.75 GiB, and the rest is buffers of collectives. (An accounting of the total, not measured part by part.)
- **It is as fast as DDP here**, with a third of DDP's memory.
- How much time it saves depends on how slow an `all_gather` is next to the compute. On T4s without a fast link between the cards it is a lot. Measure on your own hardware.

### Is `False` the same as DDP?

No. Between forward and backward a rank does hold all the weights in full, like DDP. Everything else stays sharded:

| | DDP | FSDP2, `reshard_after_forward=False` | FSDP2, default |
|---|---|---|---|
| Weights during forward and backward | full | full: all of them when backward starts | full for one group at a time |
| Weights between steps | full | shards | shards |
| Gradients after backward | full | shards | shards |
| Optimizer state | full | shards | shards |
| `all_gather`s per group and step | | 1 | 2 |
| Sent per step ([What it costs](./01-how-it-works.md#what-it-costs)) | 2 units | 2 units | 3 units |
| Peak memory, measured above | 9.00 GiB (7.50) | 2.84 GiB | 1.96 GiB |

- **The weights are only 1 of the 4 parts** DDP keeps in full (weights, gradients, two AdamW tensors). `False` gives back the saving on that one part, and only for a part of the step. The gradients and the optimizer state, 3 of the 4 parts, stay at a quarter.
- **It sends as much as DDP**: one `all_gather` and one `reduce_scatter` per group move about what DDP's `all_reduce` moves.

Other names for the same thing:

| Name | Weights | Gradients | Optimizer state | In FSDP2 |
|---|---|---|---|---|
| ZeRO stage 1 | full | full | sharded | |
| ZeRO stage 2 | full | sharded | sharded | close to `reshard_after_forward=False` |
| ZeRO stage 3 | sharded | sharded | sharded | `reshard_after_forward=True` |
| FSDP1 `SHARD_GRAD_OP` | sharded between steps, full from forward to backward | sharded | sharded | `reshard_after_forward=False` |
| FSDP1 `FULL_SHARD` | sharded | sharded | sharded | `reshard_after_forward=True` |

- **`False` is ZeRO stage 2 at the peak**: full weights on every GPU while the step computes, gradients and optimizer state sharded. The difference is between steps: ZeRO stage 2 keeps the full weights all the time, and FSDP frees them after backward and gathers them again at the next forward. (The stages are from the [ZeRO paper](https://arxiv.org/abs/1910.02054). DeepSpeed was not run for these notes.)
- **In [FSDP1](../04-fsdp1/01-how-it-works.md) it is `ShardingStrategy.SHARD_GRAD_OP`**, measured there with the same 9 against 5 gathers.

### It is set per group

The argument belongs to one `fully_shard` call, so every group can have its own value:

```python
torch.manual_seed(0)
model = Net().to(device)
for i, block in enumerate(model.blocks):
    fully_shard(block, mesh=mesh, reshard_after_forward=(i < 2))  # free blocks 0 and 1, keep blocks 2 and 3
fully_shard(model, mesh=mesh)

counts = collectives_in_one_step(model)
if rank == 0:
    show("blocks 2 and 3 kept:", counts)
# [rank 0] blocks 2 and 3 kept: {'all_gather': 7, 'reduce_scatter': 5, 'all_reduce': 0}
```

Two blocks kept, two gathers saved: 7 instead of 9. So the choice is not all or nothing: keep as many groups as the memory allows.

It can also be changed later with `module.set_reshard_after_forward(...)`, which is how [evaluation](./02-usage.md#evaluation-and-inference) keeps the weights over many forwards.

### An `int`: free only partly

A value between the two. After forward the weights are not freed down to this rank's own piece, but to pieces over a smaller group of that many ranks, for example the GPUs of one machine. The backward gather then stays inside that group. The value must divide the number of ranks, and be neither 1 nor all of them.

With 4 ranks and the value 2:

```python
model = sharded_net(reshard_after_forward=2)  # after forward, keep pieces over groups of 2 ranks


def state():
    w = model.blocks[0].fc1.weight
    return f"{w.placements} on a {tuple(w.device_mesh.shape)} mesh, my piece {tuple(w.to_local().shape)}"


x, y = make_batch(0)
loss = F.cross_entropy(model(x), y)
after_forward = state()
loss.backward()
after_backward = state()

if rank == 0:
    show("after forward: ", after_forward)
    show("after backward:", after_backward)
# [rank 0] after forward:  (Replicate(), Shard(dim=0)) on a (2, 2) mesh, my piece (128, 64)
# [rank 0] after backward: (Shard(dim=0),) on a (4,) mesh, my piece (64, 64)
```

After forward each rank holds half of the weight instead of a quarter, laid out like [HSDP](#hsdp-replicate-and-shard): two groups of 2 ranks, each group holding the whole weight. The gather for backward then only has to happen inside a group of 2.

### Which one to use

| Situation | Setting |
|---|---|
| Memory is what you are short of | the default |
| The model fits with room to spare, and you use FSDP for its smaller gradients and optimizer state | `False` everywhere |
| Some room, not enough for all the weights | `False` for as many groups as fit, the default for the rest |
| Many machines, slow links between them | an `int`: the number of GPUs per machine (or [HSDP](#hsdp-replicate-and-shard)) |
| Evaluation over many batches | `set_reshard_after_forward(False)`, see [evaluation](./02-usage.md#evaluation-and-inference) |

> [!TIP]
> Start with the default. If the peak memory leaves room, try `False` and compare the time per step: the gain is one `all_gather` per block, so it is large when the links between the GPUs are slow and small when they are fast.

> [!NOTE]
> It does nothing for activation memory, and the full gradient of a block still appears during its backward either way. It only decides how long the full **weights** stay.

---

## Choosing the groups

One `fully_shard` call is one group, and a group is gathered as a whole ([Groups](./01-how-it-works.md#groups)).

- **One group per block** is the standard choice. The peak is one block.
- **Do not leave large modules to the root.** The root group is gathered when the forward starts and stays in memory until the end of backward. A large embedding or output layer in the root is held for the whole step. Give it its own `fully_shard` call before the root.
- **`fully_shard([a, b])`** with a list makes one group out of several modules, when they are small and always used together.
- **Only the root** means one group for the whole model: 1 `all_gather` per step, and no memory saved at the peak.

---

## Prefetching

FSDP already starts gathering the next group while the current one computes. These two methods let a group start **more** gathers early, for more overlap at the cost of more memory held at once.

```python
model = sharded_net()
blocks = list(model.blocks)

for i, block in enumerate(blocks):
    block.set_modules_to_forward_prefetch(blocks[i + 1:i + 3])          # while running block i, start gathering i+1 and i+2
    block.set_modules_to_backward_prefetch(blocks[max(i - 2, 0):i][::-1])  # in backward: i-1 and i-2

counts = collectives_in_one_step(model)
if rank == 0:
    show("one step:", counts)
# [rank 0] one step: {'all_gather': 9, 'reduce_scatter': 5, 'all_reduce': 0}
```

The number of collectives is unchanged. Only their timing changes: with two groups prefetched, up to three groups can be gathered at the same moment. On the [403M-parameter benchmark](./01-how-it-works.md#measured-memory-against-ddp) it did not help: 954 ms per step against 955 ms, and the peak went from 1.96 GiB to 2.05 GiB. FSDP's own prefetch of the next group already covers what there is to overlap on this machine. Try it when the links are slower than the compute.

---

## HSDP: replicate and shard

**HSDP** stands for **Hybrid Sharded Data Parallel**: hybrid because it mixes DDP (whole copies of the model) with FSDP (each copy sharded). On a **2D mesh**, `fully_shard` shards the weights along the **last** dim and replicates them along the first: several copies of the model, each copy sharded over a few GPUs.

<img src="images/fsdp2_hsdp_mesh.svg" alt="A 2 by 2 mesh of ranks. Ranks 0 and 1 are copy 0 of the model and ranks 2 and 3 are copy 1. Within a copy, the first rank holds rows 0 to 127 of a weight and the second holds rows 128 to 255. Left: all_gather and reduce_scatter happen inside one copy, between ranks 0 and 1 and between ranks 2 and 3. Right: all_reduce happens between ranks that hold the same rows, 0 and 2, and 1 and 3." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
# 2 replicas x 2 shards. The LAST mesh dim is the one parameters are sharded over.
mesh_2d = init_device_mesh(device, (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
model = sharded_net(mesh=mesh_2d)
w = model.blocks[0].fc1.weight

show("coordinate", mesh_2d.get_coordinate(), "|", w.placements, "| my shard of fc1.weight:", tuple(w.to_local().shape))

counts = collectives_in_one_step(model)
model.zero_grad()
model.set_requires_all_reduce(False)  # skip the step between the replicas
counts_no_all_reduce = collectives_in_one_step(model)
if rank == 0:
    show("one step:", counts)
    show("with set_requires_all_reduce(False):", counts_no_all_reduce)
# [rank 0] coordinate (0, 0) | (Replicate(), Shard(dim=0)) | my shard of fc1.weight: (128, 64)
# [rank 0] one step: {'all_gather': 9, 'reduce_scatter': 5, 'all_reduce': 5}
# [rank 0] with set_requires_all_reduce(False): {'all_gather': 9, 'reduce_scatter': 5, 'all_reduce': 0}
# [rank 1] coordinate (0, 1) | (Replicate(), Shard(dim=0)) | my shard of fc1.weight: (128, 64)
# [rank 2] coordinate (1, 0) | (Replicate(), Shard(dim=0)) | my shard of fc1.weight: (128, 64)
# [rank 3] coordinate (1, 1) | (Replicate(), Shard(dim=0)) | my shard of fc1.weight: (128, 64)
```

- **Placements are `(Replicate(), Shard(0))`**: one entry per mesh dim, as on the [DTensor page](../02-device-mesh-and-dtensor.md#on-a-2d-mesh). Each rank holds half of the weight, not a quarter.
- **The `all_gather` and `reduce_scatter` run inside one copy**, over 2 ranks instead of 4.
- **A third collective appears: an `all_reduce`** of the sharded gradients between the copies, so that all copies stay identical. That is the DDP step, applied to shards.
- **`set_requires_all_reduce(False)`** skips it, for gradient accumulation where the copies only need to agree on the last micro-batch.

Why use it: with many machines, shard over the GPUs **inside** a machine, where the links are fast, and replicate **across** machines. The large and frequent `all_gather`s then never leave a machine. Only the `all_reduce` of gradients, already cut down to shards, crosses the slow links. The price is memory: each rank stores `1 / (GPUs per machine)` of the model instead of `1 / (all GPUs)`.

---

## CPU offload: `offload_policy`

FSDP's stored pieces (each rank's shards of the weights, the gradients and the optimizer state) normally live on the GPU. `CPUOffloadPolicy` keeps them in **CPU memory** instead. The GPU then holds only what is gathered for the block that is running, and the activations.

```python
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

policy = CPUOffloadPolicy()  # pin_memory=True by default
for block in model.blocks:
    fully_shard(block, mesh=mesh, offload_policy=policy)
fully_shard(model, mesh=mesh, offload_policy=policy)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # steps on CPU: the parameters it holds are on CPU
```

The training loop does not change. What moves, per step:

```text
before a block's all_gather     its weight shards are copied   CPU -> GPU
the block runs                  as usual, on the GPU
after its reduce_scatter        its gradient shards are copied GPU -> CPU
optimizer.step()                on the CPU, with CPU optimizer state
```

| | Default | `CPUOffloadPolicy()` |
|---|---|---|
| Shards of weights, gradients, optimizer state | GPU | CPU |
| Gathered weights of the running block, activations | GPU | GPU |
| `optimizer.step()` | GPU | CPU |
| Extra work per step | | two copies per group, and a slower optimizer step |

- **Use it when even the shards do not fit on the GPU**, or to leave more room for activations. It trades speed for GPU memory: the last resort after sharding itself.
- **`pin_memory=True`** (the default) pins the CPU memory of the shards and gradients. That makes the copies faster and lets them overlap with compute. Pinned memory cannot be used by other processes: set `pin_memory=False` when CPU memory is short.
- **Pass it to every `fully_shard` call**, like `mp_policy`.
- **It has no effect on what is gathered**: [`reshard_after_forward`](#reshard_after_forward) still decides how long the full weights stay on the GPU.

Measured on the [403M-parameter benchmark](./01-how-it-works.md#measured-memory-against-ddp), with the model built on CPU so that it never sits on the GPU in full:

| | Peak GPU memory | Time per step |
|---|---|---|
| FSDP2, default | 1.96 GiB | 955 ms |
| `CPUOffloadPolicy()` | 0.56 GiB | 2221 ms |
| `CPUOffloadPolicy(pin_memory=False)` | 0.56 GiB | 2567 ms |

- **3.5 times less GPU memory, 2.3 times slower.** The time goes into the copies and into AdamW stepping on the CPU.
- **Pinning helps**: 2221 ms against 2567 ms.
- Checked in a small run: the weight a block computes with is on `cuda:0`, and the stored shard, its gradient and AdamW's state are on `cpu`.

---

## Other arguments

```python
from torch.distributed.tensor import Shard

torch.manual_seed(0)
a = nn.Linear(8, 4).to(device)
fully_shard(a, mesh=mesh, ignored_params={a.bias})  # FSDP leaves the bias alone

torch.manual_seed(0)
b = nn.Linear(8, 4).to(device)
fully_shard(b, mesh=mesh, shard_placement_fn=lambda p: Shard(1) if p.ndim == 2 else None)  # cut the weight by columns

if rank == 0:
    show("ignored bias is a DTensor:", isinstance(a.bias, DTensor), "| weight:", a.weight.placements)
    show("weight", b.weight.placements, "local", tuple(b.weight.to_local().shape), "| bias", b.bias.placements)
# [rank 0] ignored bias is a DTensor: False | weight: (Shard(dim=0),)
# [rank 0] weight (Shard(dim=1),) local (4, 2) | bias (Shard(dim=0),)
```

| Argument | What it does |
|---|---|
| `ignored_params` | A set of parameters FSDP does not touch: not sharded, not moved, gradients not reduced. They stay ordinary tensors, and keeping them in sync across ranks is your job. |
| `shard_placement_fn` | Called once per parameter. Return `Shard(dim)` to cut that parameter along another dim than 0. The size of that dim must be divisible by the number of ranks. |
| `offload_policy=CPUOffloadPolicy()` | Keeps the shards, gradients and optimizer state in CPU memory and runs the optimizer step on CPU. See [CPU offload](#cpu-offload-offload_policy). |
| `dp_mesh_dims` | For a model whose parameters are already `DTensor`s on a larger mesh, as with [tensor parallelism](../06-tensor-parallelism/intro.md) plus FSDP: names the mesh dims FSDP should shard and replicate over. From the docstring, not run here. |

---

## Gotchas

- **Create the optimizer after `fully_shard`.** `fully_shard` replaces the parameters. An optimizer made before holds the old ones. Nothing fails: the step runs and the model does not change.

  ```python
  torch.manual_seed(0)
  model = Net().to(device)
  optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # WRONG: created before fully_shard

  for block in model.blocks:
      fully_shard(block, mesh=mesh)
  fully_shard(model, mesh=mesh)

  before = model.blocks[0].fc1.weight.full_tensor().clone()
  x, y = make_batch(0)
  F.cross_entropy(model(x), y).backward()
  optimizer.step()  # no error
  changed_wrong = not torch.equal(before, model.blocks[0].fc1.weight.full_tensor())

  optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # RIGHT: created after
  optimizer.step()
  changed_right = not torch.equal(before, model.blocks[0].fc1.weight.full_tensor())

  if rank == 0:
      show("optimizer made before fully_shard: weights changed =", changed_wrong, "| made after: weights changed =", changed_right)
  # [rank 0] optimizer made before fully_shard: weights changed = False | made after: weights changed = True
  ```

- **`model.to(device)` before `fully_shard` needs the whole model to fit on one GPU.** For a model that only fits sharded, build it on the `meta` device. See [A model that does not fit on one GPU](./02-usage.md#a-model-that-does-not-fit-on-one-gpu).
- **Calling `fully_shard` only on the root** gives no memory saving at the peak. See [Choosing the groups](#choosing-the-groups).
- **`copy.deepcopy` does not work on a sharded model.** For an EMA copy or a reference copy, build a second model and load the state dict into it.

  ```python
  import copy

  model = sharded_net()
  try:
      ema = copy.deepcopy(model)
  except AssertionError as e:
      if rank == 0:
          show("AssertionError:", e)
  # [rank 0] AssertionError: FSDP does not support deepcopy. Please use state dict for serialization.
  ```

  The right way: build a **second sharded model** and copy the state dict into it. Here for an EMA (a running average of the weights):

  ```python
  model = sharded_net()
  ema = sharded_net()                      # a second model, built and sharded the same way
  ema.load_state_dict(model.state_dict())  # shard to shard
  ema.requires_grad_(False)


  @torch.no_grad()
  def update_ema(ema, model, decay=0.999):
      for e, p in zip(ema.parameters(), model.parameters()):
          e.mul_(decay).add_(p.detach(), alpha=1 - decay)  # every rank updates its own shard


  # in the training loop, after optimizer.step():
  update_ema(ema, model)
  ```

  - **The copy is sharded too**: it costs a quarter of the model per rank, not a full model.
  - **The update sends nothing.** Both models are cut the same way, so each rank averages its own piece (0 `all_gather`s, counted).
  - **Use it like any FSDP model**: `ema(x)` under `torch.no_grad()` for evaluation, and save it with DCP next to the model.
  - "Built the same way" means the same `fully_shard` calls on the same mesh. For a big model, build the second one on the [`meta` device](./02-usage.md#a-model-that-does-not-fit-on-one-gpu) too.

  For a small model there is a shortcut: `copy.deepcopy` the plain model **before** `fully_shard`, then shard both:

  ```python
  import copy

  torch.manual_seed(0)
  model = Net().to(device)
  ema = copy.deepcopy(model)  # fine: nothing is sharded yet
  for m in (model, ema):
      for block in m.blocks:
          fully_shard(block, mesh=mesh)
      fully_shard(m, mesh=mesh)
  ```

  With both, the EMA weights matched `decay * old + (1 - decay) * new`.

- **Only `forward()` gathers the weights.** A model called through another method, such as `generate` or `encode`, runs with sharded weights and fails. Register the method:

  ```python
  from torch.distributed.fsdp import register_fsdp_forward_method


  class Encoder(nn.Module):
      def __init__(self):
          super().__init__()
          self.fc = nn.Linear(20, 8)

      def forward(self, x):
          return self.fc(x)

      def encode(self, x):  # a second entry point that also uses the weights
          return torch.tanh(self.fc(x))


  torch.manual_seed(0)
  encoder = Encoder().to(device)
  fully_shard(encoder, mesh=mesh)
  x, _ = make_batch(0)

  try:
      encoder.encode(x)  # FSDP only gathers the weights for forward()
  except RuntimeError as e:
      if rank == 0:
          show("RuntimeError:", str(e).split(",")[0])

  register_fsdp_forward_method(encoder, "encode")
  out = encoder.encode(x)
  if rank == 0:
      show("after register_fsdp_forward_method:", tuple(out.shape))
  # [rank 0] RuntimeError: aten.addmm.default got mixed torch.Tensor and DTensor
  # [rank 0] after register_fsdp_forward_method: (32, 8)
  ```

- **A parameter with fewer rows than ranks leaves some ranks with an empty shard.** It works, but code that assumes every rank has data does not.

  ```python
  torch.manual_seed(0)
  layer = nn.Linear(8, 2).to(device)  # the weight has 2 rows, and there are 4 ranks
  fully_shard(layer, mesh=mesh)
  show("my shard of the weight:", tuple(layer.weight.to_local().shape), "| of the bias:", tuple(layer.bias.to_local().shape))
  # [rank 0] my shard of the weight: (1, 8) | of the bias: (1,)
  # [rank 1] my shard of the weight: (1, 8) | of the bias: (1,)
  # [rank 2] my shard of the weight: (0, 8) | of the bias: (0,)
  # [rank 3] my shard of the weight: (0, 8) | of the bias: (0,)
  ```

- **`param.shape` is the full shape.** Use `param.to_local().shape` for what this rank stores.
- **`unshard()` and `reshard()` are not recursive.** Call them on every `FSDPModule`. See [evaluation](./02-usage.md#evaluation-and-inference).
- **The methods that communicate are collectives.** `model(x)`, `loss.backward()`, `full_tensor()`, `clip_grad_norm_`, `dcp.save`: every rank has to call them. One of them inside `if rank == 0:` hangs the run.
- **Do not change weights between forward and backward.** The backward gather may still see the old values (from the docstring).
- **After an exception inside forward or backward**, FSDP's bookkeeping for that step is left half done. Call `model.reset_iter_state()` on the root before the next step (from the docstring, not run here).
- **Unsynced gradient accumulation keeps full-size gradients.** See [gradient accumulation](./02-usage.md#gradient-accumulation).
- **Loading a checkpoint into a fresh optimizer can silently load nothing.** See [Checkpointing](./03-checkpointing.md#why-not-just-the-two-state-dicts).
- **It does not reduce activation memory.** Every rank still runs its full batch through the full model. For that, use [mixed precision](../../02-training-techniques/01-mixed-precision.md) and [activation checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md).

---

## References

- [`fully_shard` documentation (2.15)](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)
- [`torch.distributed.checkpoint` documentation (2.15)](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [TorchTitan](https://github.com/pytorch/torchtitan): a full training codebase built on FSDP2
