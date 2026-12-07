# FSDP2 (`fully_shard`)

**Fully Sharded Data Parallel.** Like [DDP](../03-ddp/intro.md), every GPU trains on its own batch. Unlike DDP, no GPU holds the whole model: every weight, its gradient and its optimizer state are cut into one piece per GPU. The full weights of a block are gathered just before the block runs and freed right after.

```python
for block in model.blocks:
    fully_shard(block)   # one group per block
fully_shard(model)       # the root takes what is left

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # after fully_shard
```

FSDP2 is the current implementation in PyTorch: the function `torch.distributed.fsdp.fully_shard`, built on [DTensor](../02-device-mesh-and-dtensor.md). The older, class-based implementation is [FSDP1](../04-fsdp1/intro.md).

Read the pages in order. Each one builds on the one before.

- [How It Works](./01-how-it-works.md): what DDP wastes, how sharding fixes it, one weight done by hand, a trace of a real step, and measured memory against DDP.
- [Usage](./02-usage.md): applying `fully_shard`, the training loop, gradient clipping, mixed precision, gradient accumulation, evaluation.
- [Checkpointing](./03-checkpointing.md): saving and loading sharded state with `torch.distributed.checkpoint`, loading on a different number of GPUs, and getting one normal file.
- [Tuning & Gotchas](./04-tuning-and-gotchas.md): trading memory for communication, groups, prefetching, HSDP on a 2D mesh, and the mistakes that fail silently.
