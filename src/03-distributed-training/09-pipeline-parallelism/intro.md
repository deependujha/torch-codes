# Pipeline Parallelism

Cut the model by depth into **stages** and give each GPU one stage. A batch flows through the GPUs like items on an assembly line: activations go forward from stage to stage, gradients come back the same way.

```python
stage = PipelineStage(my_part_of_the_model, stage_index=rank, num_stages=world_size, device=device)
schedule = Schedule1F1B(stage, n_microbatches=8, loss_fn=loss_fn)
schedule.step(x, target=y, losses=losses)   # forward and backward of the whole batch, across all ranks
```

Use it when the model does not fit on one GPU and the network between the GPUs is too slow to move weights around every step: only one activation tensor crosses between two neighbours.

Read the pages in order. Each one builds on the one before.

- [How It Works](./01-how-it-works.md): stages, what crosses between ranks, why the batch is cut into microbatches, the bubble, a two-stage pipeline written by hand.
- [Usage](./02-usage.md): `torch.distributed.pipelining`: `PipelineStage`, the tracer, `schedule.step`, a complete training script checked against one process.
- [Schedules](./03-schedules.md): GPipe, 1F1B, Interleaved 1F1B, Looped BFS, the zero bubble schedules and DualPipeV, with timelines and measured memory.
- [Gotchas & Practice](./04-gotchas-and-practice.md): the rules that break a pipeline, gradient clipping, checkpoints, combining with DDP, and when not to use it.
