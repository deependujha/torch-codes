# DeviceMesh & DTensor

Two layers on top of the [communication primitives](./01-communication-primitives.md):

- **`DeviceMesh`** arranges the ranks in a grid and creates the process group for every row and column of it.
- **`DTensor`** is a tensor spread over a mesh. It knows **how** it is spread, and runs the right collective when that has to change.

```python
mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp", "tp"))
w = distribute_tensor(weight, mesh, [Replicate(), Shard(0)])  # copied along dp, split along tp
```

Uses the [setup](./intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`.

---

## Why

Real training combines several kinds of parallelism at once. With 8 GPUs you might want 2 copies of the model, each copy split over 4 GPUs. Then:

- gradients are averaged **between the copies**: one group of ranks,
- weights are gathered **inside a copy**: other groups of ranks.

With the raw API you would call `new_group` for every such set and keep track of which rank is in which. `DeviceMesh` describes the layout once, as a grid, and hands out the groups. `DTensor` then removes the manual collectives: you state how a tensor should be laid out, and it communicates as needed.

FSDP2 and the tensor-parallel API in PyTorch are built on these two.

---

## DeviceMesh

### One dimension

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (4,), mesh_dim_names=("dp",))
show(mesh, "| ranks:", mesh.mesh.tolist(), "| my coordinate:", mesh.get_coordinate())
# [rank 0] DeviceMesh((dp=4), 'cpu', stride=(1,)) | ranks: [0, 1, 2, 3] | my coordinate: (0,)
# [rank 1] DeviceMesh((dp=4), 'cpu', stride=(1,)) | ranks: [0, 1, 2, 3] | my coordinate: (1,)
# [rank 2] DeviceMesh((dp=4), 'cpu', stride=(1,)) | ranks: [0, 1, 2, 3] | my coordinate: (2,)
# [rank 3] DeviceMesh((dp=4), 'cpu', stride=(1,)) | ranks: [0, 1, 2, 3] | my coordinate: (3,)
```

- `init_device_mesh(device_type, shape, mesh_dim_names=...)`. The product of the shape must equal the number of processes.
- It calls `init_process_group` itself if that has not been done yet.
- A 1D mesh is just the world group with a name. It is what plain DDP or FSDP uses.

### Two dimensions

The same 4 ranks as a 2 x 2 grid. Ranks are filled in row by row:

```text
            tp=0   tp=1
    dp=0  [  0      1  ]
    dp=1  [  2      3  ]
```

<img src="images/device_mesh_2d_groups.svg" alt="A 2 by 2 grid of ranks: rank 0 at (0, 0), rank 1 at (0, 1), rank 2 at (1, 0), rank 3 at (1, 1). Left: the tp groups are the rows, [0, 1] and [2, 3]. Right: the dp groups are the columns, [0, 2] and [1, 3]." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))
if rank == 0:
    show(mesh, "| ranks:", mesh.mesh.tolist())

dp_group = dist.get_process_group_ranks(mesh.get_group("dp"))
tp_group = dist.get_process_group_ranks(mesh.get_group("tp"))
show("coordinate", mesh.get_coordinate(), "| dp group", dp_group, "| tp group", tp_group)
# [rank 0] DeviceMesh((dp=2, tp=2), 'cpu', stride=(2, 1)) | ranks: [[0, 1], [2, 3]]
# [rank 0] coordinate (0, 0) | dp group [0, 2] | tp group [0, 1]
# [rank 1] coordinate (0, 1) | dp group [1, 3] | tp group [0, 1]
# [rank 2] coordinate (1, 0) | dp group [0, 2] | tp group [2, 3]
# [rank 3] coordinate (1, 1) | dp group [1, 3] | tp group [2, 3]
```

> [!WARNING]
> **The group of a dim runs along that dim.** The `dp` group (dim 0) of rank 0 is `[0, 2]`: the ranks you reach by changing the `dp` coordinate, which is a **column** of the grid. It is not "row 0". This is the same convention as `x.sum(dim=0)`, which sums down the columns.

Every rank is in exactly one group per dim. Rank 3 at coordinate `(1, 1)` is in the `dp` group `[1, 3]` and the `tp` group `[2, 3]`.

### The API

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))

if rank == 3:
    show("shape", mesh.shape, "| ndim", mesh.ndim, "| size", mesh.size(), "| size(1)", mesh.size(1))
    show("global rank", mesh.get_rank(), "| rank inside my dp group", mesh.get_local_rank("dp"), "| inside my tp group", mesh.get_local_rank("tp"))
    show("mesh['tp'] ->", mesh["tp"], "ranks", mesh["tp"].mesh.tolist())
    show("mesh['dp'] ->", mesh["dp"], "ranks", mesh["dp"].mesh.tolist())
# [rank 3] shape (2, 2) | ndim 2 | size 4 | size(1) 2
# [rank 3] global rank 3 | rank inside my dp group 1 | inside my tp group 1
# [rank 3] mesh['tp'] -> DeviceMesh((tp=2), 'cpu', stride=(1,)) ranks [2, 3]
# [rank 3] mesh['dp'] -> DeviceMesh((dp=2), 'cpu', stride=(2,)) ranks [1, 3]
```

| Call | Returns |
|---|---|
| `mesh.shape`, `mesh.ndim`, `mesh.size()`, `mesh.size(i)` | the grid's shape, number of dims, total ranks, ranks along dim `i` |
| `mesh.mesh` | the grid of global ranks, as a tensor |
| `mesh.get_coordinate()` | this rank's position in the grid |
| `mesh.get_rank()` | this rank's global rank |
| `mesh.get_local_rank(dim)` | this rank's position inside its group along `dim` |
| `mesh.get_group(dim)` | the process group along `dim` that this rank is in. `dim` is a name or an index |
| `mesh.get_all_groups()` | one group per dim |
| `mesh["tp"]` | a 1D sub-mesh: this rank's `tp` group as a mesh of its own |

`mesh["tp"]` is how a mesh is handed to a library: give FSDP the `dp` slice and tensor parallelism the `tp` slice.

### Collectives along a dim

Pass a mesh group as the `group` of any collective and it runs separately inside each group along that dim. The ranks hold 1, 2, 3, 4:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))

a = torch.tensor([rank + 1.0], device=device)  # 1, 2, 3, 4
b = a.clone()

dist.all_reduce(a, group=mesh.get_group("tp"))  # inside each row:    [0, 1] and [2, 3]
dist.all_reduce(b, group=mesh.get_group("dp"))  # inside each column: [0, 2] and [1, 3]
show("along tp:", a.tolist(), "| along dp:", b.tolist())
# [rank 0] along tp: [3.0] | along dp: [4.0]
# [rank 1] along tp: [3.0] | along dp: [6.0]
# [rank 2] along tp: [7.0] | along dp: [4.0]
# [rank 3] along tp: [7.0] | along dp: [6.0]
```

```text
values          along tp (rows)      along dp (columns)
[ 1  2 ]        [ 3  3 ]             [ 4  6 ]
[ 3  4 ]        [ 7  7 ]             [ 4  6 ]
```

One line of code ran two independent `all_reduce`s, one per group.

**Choosing the destination.** `dst` is a global rank, and a single global rank is in only one of the groups. Use `group_dst`, a position inside the group, so that the call makes sense in every group:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))
t = torch.tensor([rank + 1.0], device=device)

# group_dst is a position inside the group: 0 = the first rank of each tp group (global ranks 0 and 2)
dist.reduce(t, group=mesh.get_group("tp"), group_dst=0)
if mesh.get_local_rank("tp") == 0:
    show(t.tolist())
# [rank 0] [3.0]
# [rank 2] [7.0]
```

In each `tp` group the first member received the sum: rank 0 got `1 + 2`, rank 2 got `3 + 4`.

The mistake, with a global `dst`:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))
t = torch.tensor([rank + 1.0], device=device)

try:
    dist.reduce(t, dst=1, group=mesh.get_group("tp"))  # dst is a GLOBAL rank
    show("ok")
except ValueError as e:
    show("ValueError:", str(e).split(" <")[0])
# [rank 0] ok
# [rank 1] ok
# [rank 2] ValueError: Global rank 1 is not part of group
# [rank 3] ValueError: Global rank 1 is not part of group
```

Rank 1 is in the `tp` group `[0, 1]`, so ranks 0 and 1 are fine. For ranks 2 and 3 the group is `[2, 3]`, and rank 1 is not in it.

---

## DTensor

A `DTensor` looks like one big tensor, but each rank stores only its part. Three things define it:

| | |
|---|---|
| the local tensor | what this rank actually holds: `dt.to_local()` |
| the mesh | which ranks it is spread over: `dt.device_mesh` |
| the placements | **how** it is spread, one entry per mesh dim: `dt.placements` |

`dt.shape` is the shape of the **whole** tensor, not of the local part.

### The three placements

<img src="images/dtensor_placements.svg" alt="Three columns showing what each of 4 ranks holds of a 4 by 2 tensor with values 0 to 7. Shard(0): each rank holds one row. Replicate: each rank holds the full tensor. Partial sum: each rank holds a full-size tensor of partial values that add up to the real tensor." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

| Placement | Each rank holds | Typical use |
|---|---|---|
| `Shard(dim)` | one slice of the tensor, cut along tensor dim `dim` | a batch split over ranks, FSDP weights |
| `Replicate()` | the full tensor, identical everywhere | DDP weights |
| `Partial("sum")` | a full-size tensor that is only **part of the answer**: the true value is the sum over ranks | the result of an op, before it is reduced |

`Partial` is the one that needs a moment. It is what you have **before** an `all_reduce`: every rank has computed its share, and the shares still have to be added. DTensor keeps it as a state of its own so the reduction can be delayed, or merged with a later step.

### Creating one: `distribute_tensor`

Use it when the ranks hold **the same full tensor** and it should be spread out.

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
x = torch.arange(8.0, device=device).reshape(4, 2)  # the same tensor on every rank

sharded = distribute_tensor(x, mesh, [Shard(0)])        # cut along tensor dim 0, one piece per rank
replicated = distribute_tensor(x, mesh, [Replicate()])  # a full copy on every rank

show("Shard(0): shape", tuple(sharded.shape), "local", sharded.to_local().tolist(),
     "| Replicate: shape", tuple(replicated.shape), "local shape", tuple(replicated.to_local().shape))
# [rank 0] Shard(0): shape (4, 2) local [[0.0, 1.0]] | Replicate: shape (4, 2) local shape (4, 2)
# [rank 1] Shard(0): shape (4, 2) local [[2.0, 3.0]] | Replicate: shape (4, 2) local shape (4, 2)
# [rank 2] Shard(0): shape (4, 2) local [[4.0, 5.0]] | Replicate: shape (4, 2) local shape (4, 2)
# [rank 3] Shard(0): shape (4, 2) local [[6.0, 7.0]] | Replicate: shape (4, 2) local shape (4, 2)
```

- With `Shard(0)` each rank keeps one row. With `Replicate()` each rank keeps everything.
- `shape` is `(4, 2)` in both cases. The local shape is what differs.

What a `DTensor` prints as, and how to get everything back:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
sharded = distribute_tensor(torch.arange(8.0, device=device).reshape(4, 2), mesh, [Shard(0)])

full = sharded.full_tensor()  # a collective: every rank has to call it
if rank == 1:
    show(sharded)
    show("placements:", sharded.placements, "| full_tensor:", full.tolist())
# [rank 1] DTensor(local_tensor=tensor([[2., 3.]]), device_mesh=DeviceMesh((4,), 'cpu', stride=(1,)), placements=(Shard(dim=0),))
# [rank 1] placements: (Shard(dim=0),) | full_tensor: [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
```

`full_tensor()` gathers all the pieces and returns a normal tensor. It is a collective, so every rank must call it. Use it for debugging and small tensors: it puts the whole thing on every rank. All the ways to print a `DTensor` are in [Printing and logging](#printing-and-logging).

If the ranks do **not** hold the same tensor, `distribute_tensor` uses the data of one rank, `src_data_rank` (default 0), and ignores the others:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
local = torch.full((4,), float(rank), device=device)  # rank 0: [0,0,0,0], rank 1: [1,1,1,1], ...

sharded = distribute_tensor(local, mesh, [Shard(0)], src_data_rank=2)  # rank 2's data wins

show("had", local.tolist(), "| my shard", sharded.to_local().tolist())
# [rank 0] had [0.0, 0.0, 0.0, 0.0] | my shard [2.0]
# [rank 1] had [1.0, 1.0, 1.0, 1.0] | my shard [2.0]
# [rank 2] had [2.0, 2.0, 2.0, 2.0] | my shard [2.0]
# [rank 3] had [3.0, 3.0, 3.0, 3.0] | my shard [2.0]
```

The full tensor is rank 2's `[2, 2, 2, 2]`, cut in four. `src_data_rank=None` skips the broadcast and trusts that the ranks already agree (same seed), which saves a communication.

### Creating one: `DTensor.from_local`

Use it when each rank **already has its own piece** and you want to declare what those pieces are. No data moves.

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

mesh = init_device_mesh(device, (4,))
local = torch.tensor([float(rank)], device=device)  # every rank made its own tensor

as_shard = DTensor.from_local(local, mesh, [Shard(0)])          # "my tensor is one piece of a bigger one"
as_replicate = DTensor.from_local(local, mesh, [Replicate()])   # "my tensor is the whole thing"

show("Shard(0): shape", tuple(as_shard.shape), "full", as_shard.full_tensor().tolist(),
     "| Replicate: shape", tuple(as_replicate.shape), "full", as_replicate.full_tensor().tolist())
# [rank 0] Shard(0): shape (4,) full [0.0, 1.0, 2.0, 3.0] | Replicate: shape (1,) full [0.0]
# [rank 1] Shard(0): shape (4,) full [0.0, 1.0, 2.0, 3.0] | Replicate: shape (1,) full [1.0]
# [rank 2] Shard(0): shape (4,) full [0.0, 1.0, 2.0, 3.0] | Replicate: shape (1,) full [2.0]
# [rank 3] Shard(0): shape (4,) full [0.0, 1.0, 2.0, 3.0] | Replicate: shape (1,) full [3.0]
```

- As `Shard(0)`: the four local tensors are the four pieces of one tensor of shape `(4,)`.
- As `Replicate()`: each rank claims "this is the whole tensor", shape `(1,)`. Here that claim is **false**, since the ranks hold different values, and nothing checks it. `full_tensor()` just returns whatever the local rank has.

| | `distribute_tensor` | `DTensor.from_local` |
|---|---|---|
| Starting point | a full tensor (on one rank, or the same on all) | each rank has its own piece |
| What it does | cuts it up and hands out the pieces | wraps the piece, moves nothing |
| With `Shard` | each rank gets a slice | the local tensors **are** the slices |
| With `Replicate` | each rank gets a full copy | you promise the local tensors are identical |

### Operations

Normal PyTorch operations work on a `DTensor`. Each rank works on its local part, and the result is a `DTensor` whose placement follows from the operation:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
x = distribute_tensor(torch.arange(8.0, device=device).reshape(4, 2), mesh, [Shard(0)])

doubled = x * 2         # elementwise: each rank works on its own piece
row_sums = x.sum(1)     # along the dim that is not sharded: still local
total = x.sum()         # across the sharded dim: every rank only has its part of the answer

show("x * 2:", doubled.placements, "| x.sum(1):", row_sums.placements, row_sums.to_local().tolist(),
     "| x.sum():", total.placements, "local", total.to_local().item(), "full", total.full_tensor().item())
# [rank 0] x * 2: (Shard(dim=0),) | x.sum(1): (Shard(dim=0),) [1.0] | x.sum(): (Partial(sum),) local 1.0 full 28.0
# [rank 1] x * 2: (Shard(dim=0),) | x.sum(1): (Shard(dim=0),) [5.0] | x.sum(): (Partial(sum),) local 5.0 full 28.0
# [rank 2] x * 2: (Shard(dim=0),) | x.sum(1): (Shard(dim=0),) [9.0] | x.sum(): (Partial(sum),) local 9.0 full 28.0
# [rank 3] x * 2: (Shard(dim=0),) | x.sum(1): (Shard(dim=0),) [13.0] | x.sum(): (Partial(sum),) local 13.0 full 28.0
```

- **`x * 2`**: elementwise, every rank doubles its own piece. Still `Shard(0)`.
- **`x.sum(1)`**: sums along a dim that is not cut. Every rank can do it alone. Still `Shard(0)`.
- **`x.sum()`**: needs all pieces. Every rank sums what it has, and the result is `Partial("sum")`: local values 1, 5, 9, 13, true value 28. No communication happened yet.

> [!WARNING]
> **`.to_local()` on a `Partial` is not the answer.** It is this rank's share (13 on rank 3, not 28). Call `full_tensor()` or `redistribute` to `Replicate()` first.

A plain tensor cannot be mixed in:

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

mesh = init_device_mesh(device, (4,))
plain = torch.arange(8.0, device=device).reshape(4, 2)
x = distribute_tensor(plain, mesh, [Shard(0)])

try:
    x + plain
except RuntimeError as e:
    if rank == 0:
        show("RuntimeError:", e)

ok = x + distribute_tensor(plain, mesh, [Replicate()])  # make it a DTensor first
if rank == 0:
    show("Shard + Replicate ->", ok.placements, ok.to_local().tolist())
# [rank 0] RuntimeError: aten.add.Tensor got mixed torch.Tensor and DTensor, need to convert all torch.Tensor to DTensor before calling distributed operators!
# [rank 0] Shard + Replicate -> (Shard(dim=0),) [[0.0, 2.0]]
```

### `redistribute`

Changes the placement, and runs whatever communication that takes. This is where the collectives from the previous page come back:

<img src="images/dtensor_redistribute.svg" alt="Five placement changes and the collective each one runs. Partial to Replicate: all_reduce. Partial to Shard: reduce_scatter. Shard to Replicate: all_gather. Shard to Shard on another dim: all_to_all. Replicate to Shard: no communication." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. The mapping is from the `DTensor.redistribute` docstring in torch 2.15.*

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

mesh = init_device_mesh(device, (4,))

# every rank holds [r+1, 10(r+1), 100(r+1), 1000(r+1)], and the true value is the SUM over ranks
local = (rank + 1.0) * torch.tensor([1.0, 10.0, 100.0, 1000.0], device=device)
partial = DTensor.from_local(local, mesh, [Partial("sum")])

replicated = partial.redistribute(placements=[Replicate()])  # an all_reduce
sharded = partial.redistribute(placements=[Shard(0)])        # a reduce_scatter
back = sharded.redistribute(placements=[Replicate()])        # an all_gather

show("Replicate:", replicated.to_local().tolist(), "| Shard(0):", sharded.to_local().tolist(),
     "| Shard -> Replicate:", back.to_local().tolist())
# [rank 0] Replicate: [10.0, 100.0, 1000.0, 10000.0] | Shard(0): [10.0] | Shard -> Replicate: [10.0, 100.0, 1000.0, 10000.0]
# [rank 1] Replicate: [10.0, 100.0, 1000.0, 10000.0] | Shard(0): [100.0] | Shard -> Replicate: [10.0, 100.0, 1000.0, 10000.0]
# [rank 2] Replicate: [10.0, 100.0, 1000.0, 10000.0] | Shard(0): [1000.0] | Shard -> Replicate: [10.0, 100.0, 1000.0, 10000.0]
# [rank 3] Replicate: [10.0, 100.0, 1000.0, 10000.0] | Shard(0): [10000.0] | Shard -> Replicate: [10.0, 100.0, 1000.0, 10000.0]
```

Compare with the previous page: the same numbers as the [`all_reduce`](./01-communication-primitives.md#all_reduce), [`reduce_scatter`](./01-communication-primitives.md#reduce_scatter) and [`all_gather`](./01-communication-primitives.md#all_gather) examples, without calling any of them.

The training methods are these transitions:

| Method | Weights are | Each step |
|---|---|---|
| DDP | `Replicate` | gradients: `Partial` → `Replicate` (`all_reduce`) |
| FSDP | `Shard` | forward: `Shard` → `Replicate` (`all_gather`). Gradients: `Partial` → `Shard` (`reduce_scatter`) |

### On a 2D mesh

`placements` has **one entry per mesh dim**. Entry `i` says what happens along mesh dim `i`.

<img src="images/dtensor_2d_placements.svg" alt="A 4 by 4 tensor with values 0 to 15 on a 2 by 2 mesh. With Shard(0), Replicate: ranks 0 and 1 both hold the top two rows, ranks 2 and 3 both hold the bottom two rows. With Shard(0), Shard(1): each rank holds one 2 by 2 quadrant." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

mesh = init_device_mesh(device, (2, 2), mesh_dim_names=("dp", "tp"))
x = torch.arange(16.0, device=device).reshape(4, 4)

# one placement per MESH dim: [what happens along dp, what happens along tp]
a = distribute_tensor(x, mesh, [Shard(0), Replicate()])  # rows split over dp, copied over tp
b = distribute_tensor(x, mesh, [Shard(0), Shard(1)])     # rows split over dp, columns split over tp

show("coordinate", mesh.get_coordinate(), "| [Shard(0), Replicate()]:", a.to_local().tolist(),
     "| [Shard(0), Shard(1)]:", b.to_local().tolist())
# [rank 0] coordinate (0, 0) | [Shard(0), Replicate()]: [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]] | [Shard(0), Shard(1)]: [[0.0, 1.0], [4.0, 5.0]]
# [rank 1] coordinate (0, 1) | [Shard(0), Replicate()]: [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]] | [Shard(0), Shard(1)]: [[2.0, 3.0], [6.0, 7.0]]
# [rank 2] coordinate (1, 0) | [Shard(0), Replicate()]: [[8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]] | [Shard(0), Shard(1)]: [[8.0, 9.0], [12.0, 13.0]]
# [rank 3] coordinate (1, 1) | [Shard(0), Replicate()]: [[8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]] | [Shard(0), Shard(1)]: [[10.0, 11.0], [14.0, 15.0]]
```

- **`[Shard(0), Replicate()]`**: along `dp` the rows are split, along `tp` they are copied. Ranks 0 and 1 (same `dp` coordinate) hold the same two rows.
- **`[Shard(0), Shard(1)]`**: rows split along `dp`, columns split along `tp`. Each rank holds one quadrant.

> [!NOTE]
> Two different "dims" appear in `[Shard(0), Replicate()]`. The **position** in the list is the mesh dim. The **number inside `Shard(...)`** is the tensor dim that gets cut.

### A whole module: `distribute_module`

Applies a function to every submodule, to turn its parameters into `DTensor`s.

```python
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_module, distribute_tensor

mesh = init_device_mesh(device, (4,))


class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 8)

    def forward(self, x):
        return torch.relu(self.fc1(x) + self.fc2(x))


def shard_params(name, module, mesh):
    # called once for every submodule: replace the parameters of each Linear by sharded DTensors
    if isinstance(module, nn.Linear):
        for param_name, param in module.named_parameters():
            module.register_parameter(param_name, nn.Parameter(distribute_tensor(param, mesh, [Shard(0)])))


torch.manual_seed(0)  # the same initial weights on every rank
model = distribute_module(MyModule().to(device), mesh, partition_fn=shard_params)

x = distribute_tensor(torch.ones(2, 8, device=device), mesh, [Replicate()])
out = model(x)

if rank == 0:
    for name, param in model.named_parameters():
        show(name, "| local", tuple(param.to_local().shape), "| full", tuple(param.shape))
    show("output:", tuple(out.shape), out.placements, "| local", tuple(out.to_local().shape))
# [rank 0] fc1.weight | local (2, 8) | full (8, 8)
# [rank 0] fc1.bias | local (2,) | full (8,)
# [rank 0] fc2.weight | local (2, 8) | full (8, 8)
# [rank 0] fc2.bias | local (2,) | full (8,)
# [rank 0] output: (2, 8) (Shard(dim=1),) | local (2, 2)
```

- Each `Linear(8, 8)` weight is cut into 4 pieces of `(2, 8)` along its output dim.
- The input is replicated, the weights are sharded on dim 0, so each rank computes 2 of the 8 output features. The output comes out as `Shard(1)` without anyone asking for it: DTensor worked out the placement of the result.

This is the idea behind tensor parallelism. In practice you do not write `partition_fn` yourself: `torch.distributed.tensor.parallel.parallelize_module` does it from a plan.

### Printing and logging

`print(dt)` shows **this rank's piece**, with the mesh and the placements. It does not communicate, so it is safe anywhere, and every rank prints something different. For the whole tensor you need a collective first.

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.distributed.tensor.debug import visualize_sharding


def describe(dt):
    """One line for a log: shapes and placements, no values, no communication."""
    return f"DTensor{tuple(dt.shape)} {dt.placements} on mesh {tuple(dt.device_mesh.shape)}, local {tuple(dt.to_local().shape)}"


mesh = init_device_mesh(device, (4,))
x = distribute_tensor(torch.arange(8.0, device=device).reshape(4, 2), mesh, [Shard(0)])
total = x.sum()  # Partial(sum): every rank holds only its share

# collectives: on every rank, before the `if`
full = x.full_tensor()
total_full = total.full_tensor()

show("print(x):", x)
if rank == 1:
    show("describe(x):", describe(x))
    show("x.to_local():", x.to_local().tolist(), "| x.full_tensor():", full.tolist())
    show("total.item():", total.item(), "| total.full_tensor().item():", total_full.item())
visualize_sharding(x)  # prints a table, on rank 0 only
# [rank 0] print(x): DTensor(local_tensor=tensor([[0., 1.]]), device_mesh=DeviceMesh((4,), 'cpu', stride=(1,)), placements=(Shard(dim=0),))
# [rank 1] print(x): DTensor(local_tensor=tensor([[2., 3.]]), device_mesh=DeviceMesh((4,), 'cpu', stride=(1,)), placements=(Shard(dim=0),))
# [rank 1] describe(x): DTensor(4, 2) (Shard(dim=0),) on mesh (4,), local (1, 2)
# [rank 1] x.to_local(): [[2.0, 3.0]] | x.full_tensor(): [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
# [rank 1] total.item(): 5.0 | total.full_tensor().item(): 28.0
# [rank 2] print(x): DTensor(local_tensor=tensor([[4., 5.]]), device_mesh=DeviceMesh((4,), 'cpu', stride=(1,)), placements=(Shard(dim=0),))
# [rank 3] print(x): DTensor(local_tensor=tensor([[6., 7.]]), device_mesh=DeviceMesh((4,), 'cpu', stride=(1,)), placements=(Shard(dim=0),))
```

And the table from `visualize_sharding`, which rows and columns each rank holds:

```text
         Col 0-1
-------  ---------
Row 0-0  cpu:0
Row 1-1  cpu:1
Row 2-2  cpu:2
Row 3-3  cpu:3
```

What to use for what:

| You want | Use | Communicates |
|---|---|---|
| a quick look at this rank's piece | `print(dt)` or `dt.to_local()` | no |
| a short log line without values | `dt.shape`, `dt.placements`, `dt.device_mesh`, `dt.to_local().shape` (the `describe` above) | no |
| the values of the whole tensor | `dt.full_tensor()` on every rank, then print on one | yes |
| a scalar such as a loss or a norm | `dt.full_tensor().item()` | yes |
| who holds which rows and columns | `visualize_sharding(dt)` | no |

- **`print(dt)` on a real weight prints the whole local tensor.** For logs, print shapes and placements instead, as `describe` does.
- **`.item()` is ordinary PyTorch, not a DTensor feature.** It turns a tensor with exactly one element into a Python number. In `total.full_tensor().item()` the DTensor work is done by `full_tensor()`, which returns a normal tensor with one element (`total` is a sum), and `.item()` only takes the number out of it. The same for `x.to_local().tolist()`: `to_local()` returns a normal tensor.
- **Called on a DTensor directly, `.item()` reads this rank's local tensor** and does not communicate. So it is right only when every placement is `Replicate()`. On a `Partial` it gives this rank's share, not the value: 5.0 above, where the sum is 28.0. Reductions such as `x.sum()` and `x.norm()` return a `Partial`, so this is the usual way to get it wrong, and nothing fails.
- **When unsure, write `dt.full_tensor().item()`.** On a tensor that is already replicated, `full_tensor()` sends nothing (checked with `CommDebugMode`: 0 collectives, against 1 `all_reduce` for the `Partial` above).
- **Gather before the `if`.** `full_tensor()` is a collective. Inside `if rank == 0:` it hangs the program.
- **`visualize_sharding`** works for 1D and 2D tensors, prints once (on rank 0) and needs the `tabulate` package. On GPUs the cells read `cuda:0`, `cuda:1`, ...

---

## Gotchas

- **`dt.shape` is the global shape.** Use `dt.to_local().shape` for what is on this rank.
- **The group of a mesh dim is a column, not a row**, for dim 0. See the [warning](#two-dimensions).
- **Collectives hide inside DTensor calls.** `full_tensor()`, `redistribute()` and many operations communicate. They follow the rule for collectives: every rank must reach them. A `full_tensor()` inside `if rank == 0:` hangs the program. Compute on every rank, print on one.
- **`to_local()` of a `Partial` is only this rank's share.** So is `.item()`. See [Printing and logging](#printing-and-logging).
- **`from_local` trusts you.** With `Replicate()` nothing checks that the ranks really hold the same values. Pass `run_check=True` while debugging.
- **Uneven shards.** When the size does not divide, the split follows `torch.chunk`, and the last ranks can get less, or nothing:

  ```python
  from torch.distributed.device_mesh import init_device_mesh
  from torch.distributed.tensor import Shard, distribute_tensor

  mesh = init_device_mesh(device, (4,))
  x = distribute_tensor(torch.arange(5.0, device=device), mesh, [Shard(0)])  # 5 elements over 4 ranks
  show(x.to_local().tolist())
  # [rank 0] [0.0, 1.0]
  # [rank 1] [2.0, 3.0]
  # [rank 2] [4.0]
  # [rank 3] []
  ```

  Code that assumes every rank has data breaks on an empty shard.
- **No mixing with plain tensors.** Convert with `distribute_tensor` or `from_local` first.
- **`full_tensor()` puts everything on every rank.** Fine for a test, an out-of-memory error for real weights.
- **`mesh.size(dim)` takes an index**, not a name. `get_group` and `get_local_rank` take either.
- **Still marked experimental.** The DTensor API changes between releases. These notes are checked on torch 2.15.
