# DDP

`DistributedDataParallel`: every GPU holds a full copy of the model and trains on its own part of the data. Inside every backward pass the gradients are averaged over the GPUs, so all copies take the same optimizer step and stay identical.

```python
from torch.nn.parallel import DistributedDataParallel as DDP

ddp_model = DDP(model)  # then train as usual
```

It is the simplest way to train on several GPUs, and the right one when the model fits on a single GPU and you want more data per second. It saves time, not memory. When the model itself does not fit, go to [FSDP2](../05-fsdp2/intro.md).

Read the pages in order the first time. After that, use this index to jump to a topic.

## [How It Works](./01-how-it-works.md)

- [The idea](./01-how-it-works.md#the-idea): one model copy per GPU, gradients averaged inside backward.
- [DDP by hand](./01-how-it-works.md#ddp-by-hand): the whole method rebuilt with one `all_reduce`.
- [The same with `DistributedDataParallel`](./01-how-it-works.md#the-same-with-distributeddataparallel): the wrapper doing the same thing.
- [Why the average is the right gradient](./01-how-it-works.md#why-the-average-is-the-right-gradient): 4 GPUs with batch 8 is training with batch 32.
- [Keeping the copies identical](./01-how-it-works.md#keeping-the-copies-identical): what makes every rank's weights stay equal.
- [Buffers are different](./01-how-it-works.md#buffers-are-different): BatchNorm running statistics are copied from rank 0, not averaged.
- [When the gradients are sent](./01-how-it-works.md#when-the-gradients-are-sent): buckets, sent during backward.
- [What is sent, and what each rank holds](./01-how-it-works.md#what-is-sent-and-what-each-rank-holds)

## [Usage](./02-usage.md)

- [What changes](./02-usage.md#what-changes): single-GPU script vs DDP script, as a table.
- [A complete script](./02-usage.md#a-complete-script): a full training script that runs as it is.
- [Launching](./02-usage.md#launching): `torchrun`.
- [Batch size and learning rate](./02-usage.md#batch-size-and-learning-rate): the batch size is per rank, and what that means for the learning rate.
- [Saving and loading](./02-usage.md#saving-and-loading): `ddp_model.module.state_dict()`, one writer, `map_location`.
- [With mixed precision and gradient clipping](./02-usage.md#with-mixed-precision-and-gradient-clipping)
- [Gradient accumulation](./02-usage.md#gradient-accumulation): why to skip the sends in between.
  - [`no_sync()`](./02-usage.md#no_sync): what it does, shown on two batches.
  - [In a training loop](./02-usage.md#in-a-training-loop)
  - [With mixed precision and clipping](./02-usage.md#with-mixed-precision-and-clipping): the full loop, with the leftover group.
  - [When it is worth it](./02-usage.md#when-it-is-worth-it)
- [With activation checkpointing](./02-usage.md#with-activation-checkpointing): a minimal example, `use_reentrant=False`.
- [Reaching the model inside](./02-usage.md#reaching-the-model-inside): `.module`, and `torch.compile`.

## [Data & Evaluation](./03-data-and-evaluation.md)

- [`DistributedSampler`](./03-data-and-evaluation.md#distributedsampler): how the dataset is split between the ranks.
  - [When the size does not divide](./03-data-and-evaluation.md#when-the-size-does-not-divide): padding by repeating, or `drop_last`.
  - [`set_epoch`](./03-data-and-evaluation.md#set_epoch): without it every epoch has the same order.
- [Evaluation](./03-data-and-evaluation.md#evaluation)
  - [The padding counts samples twice](./03-data-and-evaluation.md#the-padding-counts-samples-twice)
  - [Adding up a metric](./03-data-and-evaluation.md#adding-up-a-metric): `all_reduce` the sums and the counts, then divide.
- [Gotchas](./03-data-and-evaluation.md#gotchas): data loading mistakes.

## [Gotchas & Tuning](./04-gotchas-and-tuning.md)

- [Does it scale?](./04-gotchas-and-tuning.md#does-it-scale): a measured 1 / 2 / 4 GPU benchmark, and what to do when the network is the bottleneck.
- [BatchNorm](./04-gotchas-and-tuning.md#batchnorm): what DDP changes about it.
  - [Plain BatchNorm, step by step](./04-gotchas-and-tuning.md#plain-batchnorm-step-by-step)
  - [`SyncBatchNorm`](./04-gotchas-and-tuning.md#syncbatchnorm)
  - [During evaluation](./04-gotchas-and-tuning.md#during-evaluation): `ddp_model(x)` or `ddp_model.module(x)`.
- [Unused parameters](./04-gotchas-and-tuning.md#unused-parameters): the "Expected to have finished reduction" error and its three fixes.
- [`static_graph`](./04-gotchas-and-tuning.md#static_graph): the promise, and `find_unused_parameters` compared.
  - [What it gives](./04-gotchas-and-tuning.md#what-it-gives)
  - [How the first step works](./04-gotchas-and-tuning.md#how-the-first-step-works)
  - [When backward runs inside forward](./04-gotchas-and-tuning.md#when-backward-runs-inside-forward): the Lightning manual optimization bug.
- [`gradient_as_bucket_view`](./04-gotchas-and-tuning.md#gradient_as_bucket_view): keep every gradient once instead of twice.
  - [Why the gradients exist twice](./04-gotchas-and-tuning.md#why-the-gradients-exist-twice): `.grad` and the bucket.
  - [Seeing it](./04-gotchas-and-tuning.md#seeing-it): the gradients as views into one bucket.
  - [What it saves, measured](./04-gotchas-and-tuning.md#what-it-saves-measured): 9.00 GiB against 7.50 GiB.
  - [Pros and cons](./04-gotchas-and-tuning.md#pros-and-cons)
- [Constructor arguments](./04-gotchas-and-tuning.md#constructor-arguments): every `DDP(...)` argument in one table.
- [Gotchas](./04-gotchas-and-tuning.md#gotchas): the list of things that go wrong.
