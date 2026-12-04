# Concepts

The ideas the rest of PyTorch is built on. Read these before the technique pages.

- [Module vs Parameter vs Buffer](./01-module-parameter-buffer.md): what a model is made of, and what gets trained, saved and moved.
- [train vs eval vs no_grad vs inference_mode](./02-train-eval-no-grad-inference-mode.md): two separate switches, one for layer behaviour and one for gradients, and which to use when.
- [Hooks](./03-hooks.md): functions PyTorch calls for you during forward, backward, saving and loading, to look at or change values inside a model.
