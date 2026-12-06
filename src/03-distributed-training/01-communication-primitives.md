# Communication Primitives

The functions processes use to send tensors to each other. Every distributed training method is built from these few.

```python
t = torch.tensor([rank + 1.0], device=device)  # a different value on every rank
dist.all_reduce(t)                             # now every rank holds the sum
```

Uses the [setup](./intro.md#setup-used-by-the-snippets) from the section intro: 4 processes, `rank`, `world_size`, `device`, `show`.

---

## The mental model

- **Process and rank.** N copies of the script run at the same time. Each has a `rank` from `0` to `N - 1`. Nothing is shared: a tensor created on rank 1 exists only on rank 1.
- **The code is the same, the data is not.** Every rank runs the same lines. What differs is the value of `rank`, and so the tensors.
- **Process group.** A set of ranks that can talk to each other. `init_process_group` creates the default one, the **world**, with all ranks. Smaller groups are [covered below](#groups).
- **Collective.** A communication call that involves a whole group, such as `all_reduce`. **Every rank in the group has to make the call**, and they do the exchange together.

A collective is one call on every rank, not "rank 0 calls it and the others receive". That is why the snippets have no `if rank == 0:` around the call itself.

---

## All of them at a glance

Each name is built from two words: who ends up with the result (one rank, or **all**), and what happens to the data (copied, collected, or **reduced** to one value).

| Collective | Before | After | Used for |
|---|---|---|---|
| [`broadcast`](#broadcast) | one rank has a tensor | every rank has a copy | sending the initial weights or a config |
| [`scatter`](#scatter) | one rank has a list | rank i has item i | handing out pieces of work |
| [`gather`](#gather) | every rank has a tensor | one rank has the list | collecting results on one rank |
| [`all_gather`](#all_gather) | every rank has a tensor | every rank has the list | FSDP: rebuild the full weights from the shards |
| [`reduce`](#reduce) | every rank has a tensor | one rank has the sum | a total on one rank, for logging |
| [`all_reduce`](#all_reduce) | every rank has a tensor | every rank has the sum | DDP: average the gradients |
| [`reduce_scatter`](#reduce_scatter) | every rank has a list | rank i has the sum of item i | FSDP: sum the gradients, keep only your shard |
| [`all_to_all`](#all_to_all) | every rank has a list | rank j has item j of everyone | expert parallelism: send each token to its expert |

Three of them are two simpler ones glued together, done in one step and with less data moved:

| | is the same as |
|---|---|
| `all_gather` | `gather` + `broadcast` |
| `all_reduce` | `reduce` + `broadcast` |
| `reduce_scatter` | `reduce` + `scatter` |

In every example below the ranks start with the values 1, 2, 3, 4 (`rank + 1`).

---

## One to all

### `broadcast`

One rank sends, every rank ends with a copy.

<img src="images/collective_broadcast.svg" alt="broadcast with src=2: the ranks start with 1, 2, 3, 4. Rank 2 sends its value. After, every rank holds 3." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
t = torch.tensor([rank + 1.0], device=device)  # rank 0 has 1, rank 1 has 2, ...

dist.broadcast(t, src=2)
show(t.tolist())
# [rank 0] [3.0]
# [rank 1] [3.0]
# [rank 2] [3.0]
# [rank 3] [3.0]
```

- The tensor is **overwritten in place** on the receiving ranks. It must already exist there with the right shape and dtype.
- On `src` it is the data to send. On all others it is the buffer to fill.

### `scatter`

One rank has a list with one tensor per rank. Rank `i` receives item `i`.

<img src="images/collective_scatter.svg" alt="scatter with src=0: rank 0 holds a list of four tensors. After, rank 0 has the first, rank 1 the second, rank 2 the third, rank 3 the fourth." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
out = torch.zeros(2, device=device)

if rank == 0:  # only the source needs the list: one tensor per rank, all the same size
    scatter_list = [torch.full((2,), v, device=device) for v in (1.0, 3.0, 5.0, 7.0)]
else:
    scatter_list = None

dist.scatter(out, scatter_list, src=0)
show(out.tolist())
# [rank 0] [1.0, 1.0]
# [rank 1] [3.0, 3.0]
# [rank 2] [5.0, 5.0]
# [rank 3] [7.0, 7.0]
```

- Only `src` passes the list. The others pass `None`.
- All tensors in the list must have the same size.

---

## All to one

### `gather`

The reverse of `scatter`. Every rank sends its tensor, one rank ends with the list.

<img src="images/collective_gather.svg" alt="gather with dst=2: the ranks start with 1, 2, 3, 4. After, rank 2 holds the list 1, 2, 3, 4 and the other ranks hold nothing new." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
t = torch.tensor([rank + 1.0], device=device)

# only the destination needs the buffers: one per rank
gather_list = [torch.empty_like(t) for _ in range(world_size)] if rank == 2 else None

dist.gather(t, gather_list, dst=2)
show(None if gather_list is None else [g.item() for g in gather_list])
# [rank 0] None
# [rank 1] None
# [rank 2] [1.0, 2.0, 3.0, 4.0]
# [rank 3] None
```

- Only `dst` passes the list of buffers. The result is in **rank order**.

### `reduce`

Every rank sends its tensor, and they are combined into one value on `dst`.

<img src="images/collective_reduce.svg" alt="reduce with dst=0 and op SUM: the ranks start with 1, 2, 3, 4. After, rank 0 holds 10. The tensors on the other ranks are undefined." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
t = torch.tensor([rank + 1.0], device=device)

dist.reduce(t, dst=0, op=dist.ReduceOp.SUM)
show(t.tolist())
# [rank 0] [10.0]
# [rank 1] [9.0]
# [rank 2] [7.0]
# [rank 3] [4.0]
```

> [!WARNING]
> **Only `dst` holds the result.** The tensor on the other ranks is undefined after the call. Here, with `gloo`, they hold partial sums (9, 7, 4). In my older runs on GPUs with `nccl` they were left unchanged. Either way, do not read them.

The `op` argument, for every reducing collective:

| `dist.ReduceOp` | Result |
|---|---|
| `SUM` (default) | sum |
| `AVG` | average |
| `PRODUCT` | product |
| `MIN`, `MAX` | smallest / largest |
| `BAND`, `BOR`, `BXOR` | bitwise and / or / xor, for integer tensors |

---

## All to all

### `all_gather`

Every rank sends its tensor, **every** rank ends with the list.

<img src="images/collective_all_gather.svg" alt="all_gather: the ranks start with 1, 2, 3, 4. After, every rank holds the list 1, 2, 3, 4." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
t = torch.tensor([rank + 1.0], device=device)
tensor_list = [torch.empty_like(t) for _ in range(world_size)]  # every rank needs the buffers

dist.all_gather(tensor_list, t)
show([g.item() for g in tensor_list])
# [rank 0] [1.0, 2.0, 3.0, 4.0]
# [rank 1] [1.0, 2.0, 3.0, 4.0]
# [rank 2] [1.0, 2.0, 3.0, 4.0]
# [rank 3] [1.0, 2.0, 3.0, 4.0]
```

This is how FSDP gets the full weights of a layer just before using it: every rank holds one shard, and an `all_gather` gives every rank all of them.

### `all_reduce`

Every rank sends its tensor, **every** rank ends with the combined value.

<img src="images/collective_all_reduce.svg" alt="all_reduce with op SUM: the ranks start with 1, 2, 3, 4. After, every rank holds 10." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

```python
t = torch.tensor([rank + 1.0], device=device)
m = t.clone()

dist.all_reduce(t, op=dist.ReduceOp.SUM)
dist.all_reduce(m, op=dist.ReduceOp.MAX)
show("sum", t.tolist(), "max", m.tolist())
# [rank 0] sum [10.0] max [4.0]
# [rank 1] sum [10.0] max [4.0]
# [rank 2] sum [10.0] max [4.0]
# [rank 3] sum [10.0] max [4.0]
```

- The tensor is replaced **in place** on every rank.
- This is DDP in one line: every rank computes gradients on its own batch, an `all_reduce` leaves every rank with the same averaged gradient, and every rank takes the same optimizer step.

### `reduce_scatter`

Every rank has a list with one piece per rank. The lists are summed position by position, and rank `i` receives only position `i` of the sum.

<img src="images/collective_reduce_scatter.svg" alt="reduce_scatter: rank 0 starts with 1, 10, 100, 1000, rank 1 with 2, 20, 200, 2000, rank 2 with 3, 30, 300, 3000, rank 3 with 4, 40, 400, 4000. After, rank 0 holds 10, rank 1 holds 100, rank 2 holds 1000, rank 3 holds 10000." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. Colour = the rank that receives that position.*

```python
# rank 0: [1, 10, 100, 1000]   rank 1: [2, 20, 200, 2000]   ...
t = (rank + 1.0) * torch.tensor([1.0, 10.0, 100.0, 1000.0], device=device)
input_list = list(t.chunk(world_size))  # one piece per rank
out = torch.empty(1, device=device)

dist.reduce_scatter(out, input_list, op=dist.ReduceOp.SUM)
show("had", t.tolist(), "-> got", out.tolist())
# [rank 0] had [1.0, 10.0, 100.0, 1000.0] -> got [10.0]
# [rank 1] had [2.0, 20.0, 200.0, 2000.0] -> got [100.0]
# [rank 2] had [3.0, 30.0, 300.0, 3000.0] -> got [1000.0]
# [rank 3] had [4.0, 40.0, 400.0, 4000.0] -> got [10000.0]
```

- It is `all_reduce` where each rank keeps only its own slice of the result, so only a quarter of the data comes back to each rank.
- This is the other half of FSDP: after backward every rank has a gradient for the **full** layer. A `reduce_scatter` sums them over ranks and leaves each rank with the gradient of **its own shard** only.

### `all_to_all`

Every rank has one piece **for** every rank. Rank `j` ends with piece `j` from everyone. Nothing is combined, the pieces are only moved.

<img src="images/collective_all_to_all.svg" alt="all_to_all: rank 0 starts with 0, 1, 2, 3, rank 1 with 10, 11, 12, 13, rank 2 with 20, 21, 22, 23, rank 3 with 30, 31, 32, 33. After, rank 0 holds 0, 10, 20, 30, rank 1 holds 1, 11, 21, 31, rank 2 holds 2, 12, 22, 32, rank 3 holds 3, 13, 23, 33." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram. Colour = the rank that receives that piece.*

```python
# rank r holds one piece for every rank j, with the value 10 * r + j
input_list = [torch.tensor([10.0 * rank + j], device=device) for j in range(world_size)]
output_list = [torch.empty(1, device=device) for _ in range(world_size)]

dist.all_to_all(output_list, input_list)
show("had", [t.item() for t in input_list], "-> got", [t.item() for t in output_list])
# [rank 0] had [0.0, 1.0, 2.0, 3.0] -> got [0.0, 10.0, 20.0, 30.0]
# [rank 1] had [10.0, 11.0, 12.0, 13.0] -> got [1.0, 11.0, 21.0, 31.0]
# [rank 2] had [20.0, 21.0, 22.0, 23.0] -> got [2.0, 12.0, 22.0, 32.0]
# [rank 3] had [30.0, 31.0, 32.0, 33.0] -> got [3.0, 13.0, 23.0, 33.0]
```

- Read the values as `10 x sender + receiver`. Laid out as a table of sender by receiver, `all_to_all` is a **transpose**.
- The pieces may have different sizes, as long as sender and receiver agree on each one.
- This is what a mixture-of-experts model needs when the experts live on different GPUs: each rank sorts its tokens by the expert they go to, and one `all_to_all` delivers them.

---

## Lists or one tensor

`all_gather`, `reduce_scatter` and `all_to_all` take Python lists of tensors. Each has a twin that works on **one** tensor, which is what real code uses: no list to build, and one contiguous buffer.

| List version | One-tensor version | Shapes |
|---|---|---|
| `all_gather(list, t)` | `all_gather_into_tensor(out, t)` | `out` is `world_size` times the size of `t` |
| `reduce_scatter(out, list)` | `reduce_scatter_tensor(out, t)` | `t` is `world_size` times the size of `out` |
| `all_to_all(out_list, in_list)` | `all_to_all_single(out, t)` | same size, split evenly unless you pass split sizes |

```python
t = torch.tensor([rank + 1.0], device=device)

gathered = torch.empty(world_size, device=device)  # one tensor, world_size times the input
dist.all_gather_into_tensor(gathered, t)

big = (rank + 1.0) * torch.tensor([1.0, 10.0, 100.0, 1000.0], device=device)
piece = torch.empty(1, device=device)  # one tensor, input size / world_size
dist.reduce_scatter_tensor(piece, big)

mine = 10.0 * rank + torch.arange(4.0, device=device)  # [10r, 10r+1, 10r+2, 10r+3]
swapped = torch.empty(4, device=device)
dist.all_to_all_single(swapped, mine)

show(gathered.tolist(), piece.tolist(), swapped.tolist())
# [rank 0] [1.0, 2.0, 3.0, 4.0] [10.0] [0.0, 10.0, 20.0, 30.0]
# [rank 1] [1.0, 2.0, 3.0, 4.0] [100.0] [1.0, 11.0, 21.0, 31.0]
# [rank 2] [1.0, 2.0, 3.0, 4.0] [1000.0] [2.0, 12.0, 22.0, 32.0]
# [rank 3] [1.0, 2.0, 3.0, 4.0] [10000.0] [3.0, 13.0, 23.0, 33.0]
```

The three columns are the same results as in the sections above.

---

## Point to point

`send` and `recv` move a tensor between exactly two ranks. Both block until the other side is there.

```python
if rank == 0:
    dist.send(torch.tensor([42.0], device=device), dst=1)
    show("sent")
elif rank == 1:
    buf = torch.zeros(1, device=device)
    sender = dist.recv(buf, src=0)  # blocks until the message arrives
    show("got", buf.tolist(), "from rank", sender)
else:
    show("not involved")
# [rank 0] sent
# [rank 1] got [42.0] from rank 0
# [rank 2] not involved
# [rank 3] not involved
```

Collectives are preferred where they fit: they are implemented to use the network well. Point-to-point is what pipeline parallelism uses, to pass activations from one stage to the next.

---

## Groups

Every collective takes a `group` argument. Without it, the world group (all ranks) is used. With it, the exchange happens only among the ranks of that group.

```python
pair = dist.new_group([0, 1])  # every rank must make this call, also the ranks that are not in it

t = torch.tensor([rank + 1.0], device=device)
if rank in (0, 1):
    dist.all_reduce(t, group=pair)
show(t.tolist())
# [rank 0] [3.0]
# [rank 1] [3.0]
# [rank 2] [3.0]
# [rank 3] [4.0]
```

Ranks 0 and 1 hold `1 + 2 = 3`. Ranks 2 and 3 are untouched.

- **`new_group` itself is a collective over the world.** Every rank calls it, with the same ranks in the same order, including the ranks that are not members.
- **Only the members call collectives on the group.**

### Rank inside a group

A group numbers its members again from 0. `src` and `dst` are **global** ranks. `group_src` and `group_dst` are positions **inside the group**.

```python
high = dist.new_group([2, 3])

if rank in (2, 3):
    t = torch.tensor([rank + 1.0], device=device)
    dist.broadcast(t, group=high, group_src=0)  # position 0 in the group = global rank 2
    show("rank in group:", dist.get_group_rank(high, rank), "| got", t.tolist())
# [rank 2] rank in group: 0 | got [3.0]
# [rank 3] rank in group: 1 | got [3.0]
```

Global rank 2 is position 0 in the group `[2, 3]`, so `group_src=0` means "rank 2 sends".

Building groups by hand gets messy quickly. [DeviceMesh](./02-device-mesh-and-dtensor.md) does it for you.

---

## Waiting, and not waiting

### `barrier`

Blocks until every rank of the group has reached the same line. It moves no data.

```python
dist.barrier()
```

Use it to line the ranks up: before timing something, before rank 0 reads a file that another rank writes, or to keep prints in order.

### `async_op=True`

Every collective normally returns when it is done. With `async_op=True` it returns immediately with a handle, and the exchange runs in the background.

```python
t = torch.tensor([rank + 1.0], device=device)

work = dist.all_reduce(t, async_op=True)  # returns at once
# ... do other work here, but do not read t yet ...
work.wait()                               # now t holds the result
show(t.tolist())
# [rank 0] [10.0]
# [rank 1] [10.0]
# [rank 2] [10.0]
# [rank 3] [10.0]
```

This is how communication is **overlapped** with computation: start the `all_gather` for the next layer, compute the current layer, then `wait()`.

---

## Python objects

The functions above move tensors only. For small Python objects (dicts, lists, numbers) there are pickle-based versions. They are slow, so use them for setup and logging, not inside the training step.

```python
config = [{"lr": 0.1, "seed": 7}] if rank == 0 else [None]
dist.broadcast_object_list(config, src=0)

stats = [None] * world_size
dist.all_gather_object(stats, {"rank": rank, "samples": 100 + rank})

show(config[0], "| total samples:", sum(s["samples"] for s in stats))
# [rank 0] {'lr': 0.1, 'seed': 7} | total samples: 406
# [rank 1] {'lr': 0.1, 'seed': 7} | total samples: 406
# [rank 2] {'lr': 0.1, 'seed': 7} | total samples: 406
# [rank 3] {'lr': 0.1, 'seed': 7} | total samples: 406
```

| Tensors | Objects |
|---|---|
| `broadcast` | `broadcast_object_list` |
| `gather` | `gather_object` |
| `all_gather` | `all_gather_object` |
| `scatter` | `scatter_object_list` |

---

## Gotchas

- **Every rank of the group must make the call.** A collective that only some ranks reach never finishes, and the program hangs with no error. The usual cause is a collective inside an `if rank == 0:` block, or hidden in a function called from one.
- **Same collectives in the same order on every rank.** If rank 0 calls `all_reduce` then `broadcast` and rank 1 calls them the other way round, they wait for each other forever.
- **Buffers must exist first.** The receiving tensor has to be allocated with the right shape, dtype and device before the call. The collectives write into it, they do not create it.
- **The result is written in place.** `all_reduce(t)` and `broadcast(t)` overwrite `t`. Clone it first if you still need the old value.
- **After `reduce`, only `dst` is valid.** See the [warning](#reduce).
- **`dst` / `src` are global ranks, `group_dst` / `group_src` are positions in the group.** Mixing them up raises `ValueError: Global rank ... is not part of group` on the ranks where it does not fit, and may run without error on the others.
- **Printing is not ordered.** Lines from different ranks arrive in any order. Prefix the rank, write each line in one call, and sort when reading.
- **A crash on one rank takes the others down**, usually with a confusing "connection closed by peer" error on the ranks that did not crash. The real error is in the output of the rank that failed first.
