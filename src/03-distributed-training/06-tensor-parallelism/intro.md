# Tensor Parallelism

Cut the big weight matrices of each layer into pieces, one piece per GPU. Every rank holds a slice of the weights, all ranks work on **the same batch**, and together they compute one model. No single GPU has to hold a whole layer.

```python
plan = {"mlp.fc1": ColwiseParallel(), "mlp.fc2": RowwiseParallel()}
model = parallelize_module(model, tp_mesh, plan)
```

<img src="images/tp_dp_vs_tp.svg" alt="Two panels with 4 ranks each. Data parallel: every rank holds all the weights and its own batch. Tensor parallel: every rank holds one quarter of each weight and all ranks hold the same batch." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

Read the pages in order. Each one builds on the one before.

- [How It Works](./01-how-it-works.md): the column-wise + row-wise pair, done by hand on small numbers. What is communicated in forward and backward, and what TP saves.
- [Usage](./02-usage.md): `parallelize_module`, every parallel style and its arguments, a whole transformer, a training loop checked against a single device, saving.
- [Combining & Gotchas](./03-combining-and-gotchas.md): TP together with FSDP on a 2D mesh, what it costs, what TorchTitan does, and the mistakes that fail silently.

Tensor parallelism is built on [DTensor](../02-device-mesh-and-dtensor.md) and the [collectives](../01-communication-primitives.md). [Sequence parallelism](../07-sequence-parallelism/intro.md) is an add-on to it.
