# In Practice & Gotchas

How expert parallelism (EP) is used in a real training stack, where it sits among the other kinds of parallelism, and what goes wrong.

Everything about TorchTitan on this page is from reading its source and docs in December 2026, not from running it. The examples that were run are on the [previous page](./02-from-scratch.md).

---

## TorchTitan

[TorchTitan](https://github.com/pytorch/torchtitan), PyTorch's reference codebase for large-model training, does the same round trip as the from-scratch layer: route, sort by expert, exchange counts, dispatch, run the experts, combine, weighted sum. The piece that does the communication is called a **token dispatcher**, and there are several to choose from.

| Dispatcher | Built on | Notes |
|---|---|---|
| `LocalTokenDispatcher` | nothing | no expert parallelism: only sorts the local rows by expert |
| `AllToAllTokenDispatcher` | PyTorch collectives | the reference. The same scheme as on the previous page |
| `DeepEPTokenDispatcher` | [DeepEP](https://github.com/deepseek-ai/DeepEP) v2 | NVIDIA only, needs Hopper or newer GPUs |
| `HybridEPTokenDispatcher` | the HybridEP branch of DeepEP | NVIDIA only, built for NVLink systems, can run without the CPU wait (see below) |
| Dist-MoE | a separate backend | does dispatch, expert compute and combine as one operation. Blackwell GPUs only |

What the reference dispatcher adds on top of the from-scratch layer:

- **From "by sender" to "by expert".** After the dispatch the rows are ordered by sender, then by expert. It reorders them so that all rows of one expert are contiguous, and runs all local experts in one grouped matrix multiply.
- **The count exchange and the CPU wait.** The counts are exchanged with a first `all_to_all`. The receive sizes then have to be copied from the GPU to the CPU, because the second `all_to_all` needs them as Python integers. The source marks this as a device-to-host sync.
- **A dispatcher is picked by a config transform** (`TokenDispatcherTransform`), together with `num_max_tokens_per_rank`: the most tokens one rank may dispatch per forward, which sizes the communication buffer.
- **The router is separate.** It only produces the chosen experts and their scores. Several routers exist, among them plain top-K, and variants that push the load towards balance.

### Where EP sits in the mesh

EP **does not add GPUs**. The world size is the product of the other dims:

```text
dp_replicate * dp_shard * cp * tp * pp == world_size
```

EP is a second way of grouping the same ranks, used only by the routed experts. The rule is that EP must divide `dp_shard * cp * tp`, and what is left over stays data parallel inside the expert region:

```text
edp_shard = dp_shard * cp * tp / ep
```

An example from its docs: 8 GPUs with `dp_shard=2, cp=2, tp=2`, and `ep=4`.

<img src="images/ep_mesh_regroup.svg" alt="Eight ranks drawn twice. Top: the dense layers see them as a mesh with dims dp_shard, cp and tp, so rank 0 is at (0, 0, 0) and rank 7 at (1, 1, 1). Bottom: the routed experts see the same ranks as a mesh with dims edp_shard and ep. Ranks 0 to 3 form EP group 0 and ranks 4 to 7 form EP group 1. Inside a group each rank has a different colour, the quarter of the experts it owns. Ranks 0 and 4 have the same colour." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram, after the worked example in TorchTitan's `PARALLELISM_CONTEXT.md`.*

The dense layers (attention, norms, shared experts) see the mesh `(2, 2, 2)`. The routed experts see `(edp_shard=2, ep=4)`: two groups of four ranks. Inside a group every rank owns a different quarter of the experts, and tokens travel between them. Ranks 0 and 4 own the same quarter, and FSDP shards it between the two.

- In the expert region the expert weights are sharded over the `ep` dim along the expert dim, as on the previous page. FSDP handles what is left (`edp_shard`).
- For MoE models TorchTitan requires `expert_parallel_degree >= tensor_parallel_degree`.
- The dispatch and combine regions are [saved, not recomputed](../../02-training-techniques/04-activation-checkpointing/03-selective-checkpointing-and-offload.md#torchtitan) by its default activation checkpointing policy: recomputing them would mean doing the communication twice.

---

## Keep the EP group inside a machine

The [Domyn write-up](https://www.domyn.com/blog/training-1t-moe-eu-public-infrastructure-pytorch) on preparing a 951.9B-parameter MoE run on 384 GPUs (4 per node) explains its choice this way. The token `all_to_all` sits between the router and the experts, so the layer cannot go on until it is done, and it is hard to overlap with other work. In their words:

> "Its cost is acceptable over NVLink and too high over InfiniBand."

So they limited expert parallelism to 4, one EP group per node, and used FSDP across the nodes. Each GPU holds a block of 96 of the 384 experts.

The general rule behind it:

| Communication | Can it be started early? | Where to put it |
|---|---|---|
| FSDP weight all-gather | yes: the next layer's weights can be fetched while this layer computes | fine across machines |
| EP token dispatch | no: it needs the router's output, and the experts need its result | the fastest link, inside a machine |

---

## Load imbalance

The router decides how many rows each rank gets, and it changes with every batch. The from-scratch example had ranks receiving 8 to 14 rows for 12 sent, and [24 against 0](./02-from-scratch.md#when-the-router-is-not-kind) for a batch of similar tokens.

Three things suffer:

- **Speed.** The rank with the most rows finishes last and everyone waits for it at the combine.
- **Memory.** The receive buffer and the expert activations of a rank grow with the rows it gets. A rank that suddenly receives twice the average can run out of memory in the middle of a run that was fine for days.
- **Buffer sizing.** A fixed-size buffer must either be sized for the worst case or accept that rows are lost. TorchTitan's HybridEP dispatcher has a capacity factor for exactly this: at `1.0` it reserves the worst case, below `1.0` it uses less memory and, per its docs, can drop tokens on overflow.

What is done about it:

- **Train the router to balance.** An auxiliary loss on the router, or a per-expert bias that is adjusted from the observed load (TorchTitan has both).
- **Leave headroom** in memory for the busiest rank, and measure with the real routing, not with random tokens.
- **Group experts with care.** Imbalance per rank is the sum over the experts it owns. More experts per rank averages it out.

---

## Gotchas

- **Every rank must take part in every collective**, also a rank with no rows to send or receive. Zero-size slices are fine. Skipping the call is a hang.
- **`backward()` communicates.** The backward of dispatch and combine are collectives. Every rank must call `backward()`, and the graphs must contain the same exchanges in the same order.
- **The counts need a CPU sync.** The sizes of an `all_to_all` are Python integers, so the program waits for the GPU once per MoE layer. It also blocks CUDA graphs and makes compiling the step harder. Libraries with fixed-size buffers (HybridEP in non-blocking mode) exist to remove this wait.
- **Experts need no gradient sync inside the EP group, the router does.** An expert's gradient is complete on its owner. The router, the shared experts and everything else that is replicated still need their gradients summed (DDP or FSDP over the same ranks). Across EP groups the experts are data parallel again and need syncing there.
- **The order of the rows is part of the contract.** Combine relies on results coming back in the order the rows were sent. If the dispatch is ever replayed (activation recomputation), the rows must arrive in the same order as the first time. TorchTitan's DeepEP dispatcher pays an extra sort per dispatch to guarantee that.
- **Dropped tokens are silent.** With a capacity below the worst case a row that does not fit is not computed. Check the overflow flag the library provides.
- **Top-K is not differentiable in the choice, only in the weights.** The gradient reaches the router through the scores of the chosen experts. Nothing changes here with expert parallelism, but it is why the load does not balance itself.
- **A hang looks like a slow step.** One rank with far more rows than the others, or one rank that skipped a collective, both show up as every other rank waiting in `all_to_all`.
- **Do not benchmark the dispatch alone.** What matters is the step time and the peak memory with the real routing distribution. TorchTitan's docs make the same point.
