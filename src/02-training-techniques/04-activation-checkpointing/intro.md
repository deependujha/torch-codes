# Activation Checkpointing

Do not keep the activations of a block for the backward pass. Keep only the block's input and recompute the activations during backward. Less memory, a somewhat slower step, the same gradients.

```python
from torch.utils.checkpoint import checkpoint

x = checkpoint(block, x, use_reentrant=False)  # instead of: x = block(x)
```

Read the pages in order. Each one builds on the one before.

- [How It Works](./01-how-it-works.md): why autograd keeps activations, what checkpointing does about it, and what it costs in memory and time.
- [API & Usage](./02-api-and-usage.md): `checkpoint` and `checkpoint_sequential`, how `segments` cuts a model into chunks, where to put checkpoints, gotchas.
- [Selective Checkpointing & Offload](./03-selective-checkpointing-and-offload.md): choose per op whether to save, recompute or move to CPU, and how large training runs (TorchTitan, a 1T-parameter model) use it.
