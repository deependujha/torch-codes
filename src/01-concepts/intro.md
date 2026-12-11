# Concepts

The ideas the rest of PyTorch is built on. Read these before the technique pages.

- [Module vs Parameter vs Buffer](./01-module-parameter-buffer.md): what a model is made of, and what gets trained, saved and moved.
- [train vs eval vs no_grad vs inference_mode](./02-train-eval-no-grad-inference-mode.md): two separate switches, one for layer behaviour and one for gradients, and which to use when.
- [Hooks, Backward Pass & retain_graph](./03-hooks.md): what the backward pass computes, when the graph is freed, and the functions PyTorch can call for you during forward, backward, saving and loading.
- [Core Autograd](./04-core-autograd.md): `requires_grad`, `grad_fn`, leaf tensors and `next_functions`, plus the autograd tricks used by distributed training code.
- [Dataset & DataLoader](./05-dataset-and-dataloader.md): map-style and iterable datasets, which one LLM training uses, and what the `DataLoader` arguments (`num_workers`, `pin_memory`, `collate_fn`, samplers) do.
