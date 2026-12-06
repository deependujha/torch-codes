# Training Techniques

- [Mixed Precision (AMP)](./01-mixed-precision.md): run the forward pass in 16-bit floats for speed and memory.
- [Gradient Clipping](./02-gradient-clipping.md): cap the size of the gradient so one bad batch cannot wreck training.
- [LR Schedulers](./03-lr-schedulers.md): change the learning rate during training, including `ReduceLROnPlateau`.
- [Activation Checkpointing](./04-activation-checkpointing/intro.md): keep only each block's input and recompute its activations during backward, trading time for memory. Has its own subpages.
- [Gradient Accumulation](./05-gradient-accumulation.md): add up the gradients of several small batches before one optimizer step, to get the update of a large batch.

## Setup used by the snippets

The pages in this section reuse these names. Paste this first and any snippet runs, on CPU or GPU.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

X = torch.randn(1024, 20)
y = (X.sum(dim=1) > 0).long()
train_loader = DataLoader(TensorDataset(X[:896], y[:896]), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X[896:], y[896:]), batch_size=64)

model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


@torch.no_grad()
def evaluate():
    model.eval()
    total, count = 0.0, 0
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        total += loss_fn(model(x), y).item() * len(y)
        count += len(y)
    model.train()
    return total / count
```
