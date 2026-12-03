# Concepts

The ideas the rest of PyTorch is built on. Read these before the technique pages.

- [Module vs Parameter vs Buffer](./01-module-parameter-buffer.md): the three kinds of things a model is made of, and what each one means for the optimizer, checkpoints and `.to(device)`.

## Setup used by the snippets

The pages in this section reuse these names. Paste this first and any snippet runs, on CPU or GPU.

```python
import torch
from torch import nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 2)                    # submodule
        self.p1 = nn.Parameter(torch.ones(2))        # parameter
        self.register_buffer("c1", torch.zeros(2))   # buffer
        self.t1 = torch.ones(2, requires_grad=True)  # plain tensor, NOT registered

    def forward(self, x):
        return self.l1(x) * self.p1 + self.c1 + self.t1


model = Core()
x = torch.randn(4, 2)
```

`Core` holds one of each kind of attribute, plus a plain tensor (`t1`) to show what goes wrong when something is not registered.
