# Context Parallelism

Split the **sequence** over the GPUs. Every rank holds a slice of the tokens of each sample, through the whole model. It is the method for sequences so long that the activations of one sample no longer fit on one GPU.

```python
with context_parallel(mesh, buffers=[tokens, labels], buffer_seq_dims=[1, 1]):
    loss = loss_fn(model(tokens), labels)  # every rank sees 1/N of each sequence
    loss.backward()
```

Read the pages in order. Each one builds on the one before.

- [How It Works](./01-how-it-works.md): which layers need communication and which do not, how attention gets the keys and values of the other ranks (all-gather or a ring), why the merged result is exact, and why causal attention needs load balancing.
- [Usage](./02-usage.md): ring attention written from scratch and checked against one process, forward and backward. Then the experimental `context_parallel` API of PyTorch.
- [Gotchas & Practice](./03-gotchas-and-practice.md): context parallelism next to sequence parallelism, the limits of the API, and what TorchTitan does today.
