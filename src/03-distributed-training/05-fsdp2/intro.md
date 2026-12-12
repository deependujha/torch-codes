# FSDP2 (`fully_shard`)

**Fully Sharded Data Parallel.** Like [DDP](../03-ddp/intro.md), every GPU trains on its own batch. Unlike DDP, no GPU holds the whole model: every weight, its gradient and its optimizer state are cut into one piece per GPU. The full weights of a block are gathered just before the block runs and freed right after.

```python
for block in model.blocks:
    fully_shard(block)   # one group per block
fully_shard(model)       # the root takes what is left

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # after fully_shard
```

FSDP2 is the current implementation in PyTorch: the function `torch.distributed.fsdp.fully_shard`, built on [DTensor](../02-device-mesh-and-dtensor.md). The older, class-based implementation is [FSDP1](../04-fsdp1/intro.md).

## How it differs from FSDP1

Same algorithm, different storage: FSDP1 joins all tensors of a unit into one flat 1D parameter and chunks it, FSDP2 shards every parameter by itself along dim 0 as a `DTensor`. From that follow the free sharded state dict, the unchanged module tree and names, and the deterministic memory. The full comparison, with the reasons, is in [FSDP1 vs FSDP2](../04-fsdp1/03-fsdp1-vs-fsdp2.md#what-is-different), and the short answer in [a few sentences](../04-fsdp1/03-fsdp1-vs-fsdp2.md#in-a-few-sentences).

Read the pages in order the first time: each one builds on the one before. After that, use this index to jump to a topic.

## [How It Works](./01-how-it-works.md)

- [The problem: every GPU holds everything](./01-how-it-works.md#the-problem-every-gpu-holds-everything): what DDP stores on every GPU, 4x the model.
- [The idea](./01-how-it-works.md#the-idea): shard, gather just in time, free, shard the gradient, step locally.
- [One weight, by hand](./01-how-it-works.md#one-weight-by-hand): the mechanism rebuilt with `all_gather` and `reduce_scatter`, checked against `fully_shard`.
- [A whole step](./01-how-it-works.md#a-whole-step): a trace of every collective in one training step.
- [Measured: memory against DDP](./01-how-it-works.md#measured-memory-against-ddp): peak memory and time per step of DDP and FSDP2 on 4 T4s, with the script.
- [What it costs](./01-how-it-works.md#what-it-costs): the communication per step, next to DDP's.
- [Groups](./01-how-it-works.md#groups): one `fully_shard` call is one group, and why the calls go bottom-up.
- [Where it comes from](./01-how-it-works.md#where-it-comes-from): the ZeRO stages.

## [Usage](./02-usage.md)

- [Setup for these pages](./02-usage.md#setup-for-these-pages): the model, `make_batch`, the mesh and `sharded_net`.
- [Apply it](./02-usage.md#apply-it): what `fully_shard` does to a module, and all its arguments.
- [A model that does not fit on one GPU](./02-usage.md#a-model-that-does-not-fit-on-one-gpu): build on the `meta` device, shard, `to_empty`, then load or initialise.
- [What happens to a parameter during a step](./02-usage.md#what-happens-to-a-parameter-during-a-step)
- [The training loop](./02-usage.md#the-training-loop)
- [Gradient clipping](./02-usage.md#gradient-clipping)
- [Mixed precision](./02-usage.md#mixed-precision): `MixedPrecisionPolicy`, the import and the usual values.
  - [What the policy does](./02-usage.md#what-the-policy-does): the dtypes inside a block and of what is stored.
  - [The fields](./02-usage.md#the-fields): every field, its default and the usual value.
  - [`MixedPrecisionPolicy` or `torch.autocast`?](./02-usage.md#mixedprecisionpolicy-or-torchautocast): both measured, and which to use.
  - [A different policy per module](./02-usage.md#a-different-policy-per-module): one block in `float32`, the rest in `bfloat16`.
- [Gradient accumulation](./02-usage.md#gradient-accumulation): `set_requires_gradient_sync`.
- [Evaluation and inference](./02-usage.md#evaluation-and-inference): gather once and keep the weights.
- [`FSDPModule` methods](./02-usage.md#fsdpmodule-methods): every method in one table.
- [Lightning](./02-usage.md#lightning): `configure_model` and `ModelParallelStrategy`.

## [Checkpointing](./03-checkpointing.md)

- [What there is to save](./03-checkpointing.md#what-there-is-to-save)
- [Setup for this page](./03-checkpointing.md#setup-for-this-page)
- [Save and load with DCP](./03-checkpointing.md#save-and-load-with-dcp): `torch.distributed.checkpoint`.
- [Loading on a different number of ranks](./03-checkpointing.md#loading-on-a-different-number-of-ranks)
- [Why not just the two state dicts](./03-checkpointing.md#why-not-just-the-two-state-dicts): what goes wrong with `torch.save`.
- [One normal file](./03-checkpointing.md#one-normal-file): a full state dict for use without FSDP.
  - [From a DCP checkpoint: the converter](./03-checkpointing.md#from-a-dcp-checkpoint-the-converter): `python -m torch.distributed.checkpoint.format_utils dcp_to_torch`.
  - [From the model in memory](./03-checkpointing.md#from-the-model-in-memory): `full_tensor()` per tensor, and the way back with `distribute_tensor`.
- [Gotchas](./03-checkpointing.md#gotchas)

## [Tuning & Gotchas](./04-tuning-and-gotchas.md)

- [Setup for this page](./04-tuning-and-gotchas.md#setup-for-this-page): a helper that counts the collectives of one step.
- [`reshard_after_forward`](./04-tuning-and-gotchas.md#reshard_after_forward): free a group's full weights after its forward, or keep them for backward.
  - [The values](./04-tuning-and-gotchas.md#the-values): `True`, `False`, an `int`, `None`, and the root's default.
  - [What changes in a step](./04-tuning-and-gotchas.md#what-changes-in-a-step): the gathers counted, and the full weights a rank holds at each moment.
  - [Memory and time, measured](./04-tuning-and-gotchas.md#memory-and-time-measured): 1.96 GiB and 910 ms against 2.84 GiB and 681 ms.
  - [Is `False` the same as DDP?](./04-tuning-and-gotchas.md#is-false-the-same-as-ddp): no, and how it relates to ZeRO stage 2 and FSDP1's `SHARD_GRAD_OP`.
  - [It is set per group](./04-tuning-and-gotchas.md#it-is-set-per-group): keep some blocks and free others.
  - [An `int`: free only partly](./04-tuning-and-gotchas.md#an-int-free-only-partly)
  - [Which one to use](./04-tuning-and-gotchas.md#which-one-to-use)
- [Choosing the groups](./04-tuning-and-gotchas.md#choosing-the-groups)
- [Prefetching](./04-tuning-and-gotchas.md#prefetching): start more gathers early.
- [HSDP: replicate and shard](./04-tuning-and-gotchas.md#hsdp-replicate-and-shard): Hybrid Sharded Data Parallel, `fully_shard` on a 2D mesh.
- [CPU offload: `offload_policy`](./04-tuning-and-gotchas.md#cpu-offload-offload_policy): keep the shards, gradients and optimizer state in CPU memory.
- [Other arguments](./04-tuning-and-gotchas.md#other-arguments): `ignored_params`, `shard_placement_fn`, `dp_mesh_dims`.
- [Gotchas](./04-tuning-and-gotchas.md#gotchas): the mistakes that fail silently, each with a snippet.
- [References](./04-tuning-and-gotchas.md#references)
