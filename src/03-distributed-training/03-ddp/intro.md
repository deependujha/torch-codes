# DDP

`DistributedDataParallel`: every GPU holds a full copy of the model and trains on its own part of the data. Inside every backward pass the gradients are averaged over the GPUs, so all copies take the same optimizer step and stay identical.

```python
from torch.nn.parallel import DistributedDataParallel as DDP

ddp_model = DDP(model)  # then train as usual
```

It is the simplest way to train on several GPUs, and the right one when the model fits on a single GPU and you want more data per second. It saves time, not memory. When the model itself does not fit, go to [FSDP2](../05-fsdp2/intro.md).

Read the pages in order.

- [How It Works](./01-how-it-works.md): DDP rebuilt by hand with one `all_reduce`, why the average is the right gradient, what is sent and when.
- [Usage](./02-usage.md): a complete training script, launching it, batch size and learning rate, saving and loading, mixed precision, gradient accumulation with `no_sync`.
- [Data & Evaluation](./03-data-and-evaluation.md): `DistributedSampler`, `set_epoch`, and how to count every validation sample exactly once.
- [Gotchas & Tuning](./04-gotchas-and-tuning.md): when DDP scales and when it does not (measured), BatchNorm and `SyncBatchNorm` in training and evaluation, unused parameters and `static_graph`, the constructor arguments.
