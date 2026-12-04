# Module vs Parameter vs Buffer

A model keeps its tensors in two ways:

- A **parameter** is a tensor the optimizer trains. Example: the weight and bias of a `Linear` layer.
- A **buffer** is a tensor that is not trained, but is still saved and moved with the model. Example: the running mean of a `BatchNorm` layer, an attention mask.

A **module** is the box that holds them. It can also hold other modules. `nn.Linear` is a module, and so is your whole model.

| | Parameter | Buffer | Plain tensor attribute |
|---|---|---|---|
| Trained by the optimizer | yes | no | no |
| Saved in `state_dict()` | yes | yes | no |
| Moved by `model.to(...)` | yes | yes | no |

The last column is a tensor you just assign with `self.x = torch.ones(2)`. It gets nothing, and PyTorch does not warn you. Most gotchas on this page come from it.

---

## Setup

Every snippet on this page uses this model. It has one of each kind, plus a plain tensor `t1` that is there on purpose to show what goes wrong.

```python
import torch
from torch import nn

torch.manual_seed(0)


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 2)                    # module inside a module
        self.p1 = nn.Parameter(torch.ones(2))        # parameter
        self.register_buffer("c1", torch.zeros(2))   # buffer
        self.t1 = torch.ones(2, requires_grad=True)  # plain tensor (a mistake, see Gotchas)

    def forward(self, x):
        return self.l1(x) * self.p1 + self.c1 + self.t1


model = Core()
x = torch.randn(4, 2)
```

Everything runs on CPU.

---

## PyTorch

### What is inside a model

```python
for name, p in model.named_parameters():
    print(name, tuple(p.shape), p.requires_grad)
# p1 (2,) True
# l1.weight (2, 2) True
# l1.bias (2,) True

for name, b in model.named_buffers():
    print(name, tuple(b.shape), b.requires_grad)
# c1 (2,) False

print(list(model.state_dict().keys()))
# ['p1', 'c1', 'l1.weight', 'l1.bias']
```

- Names like `l1.weight` come from the inner module `l1`. Both calls look inside inner modules too.
- `state_dict()` is all parameters plus all buffers. This is what you save as a checkpoint.
- `t1` is in none of the three lists.
- `print(model)` only shows inner modules (`l1`). It does not list `p1` or `c1`.

### Parameters

You make one by wrapping a tensor in `nn.Parameter` and assigning it to `self`. One training step changes it:

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

loss = model(x).sum()
loss.backward()

print(model.p1.grad)  # tensor([-0.7747,  0.1025])
print(model.c1.grad)  # None

optimizer.step()

print(model.p1.data)  # tensor([1.0775, 0.9897])   changed
print(model.c1)       # tensor([0., 0.])           buffer, not changed
```

**Freezing** a parameter means turning off its gradient. It is still a parameter and still saved, it just stops learning:

```python
model.l1.requires_grad_(False)

print([(n, p.requires_grad) for n, p in model.named_parameters()])
# [('p1', True), ('l1.weight', False), ('l1.bias', False)]

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(total, trainable)  # 8 2

model.l1.requires_grad_(True)  # undo
```

**Setting values by hand.** Copy into the parameter under `no_grad`. Assigning a plain tensor to the name is an error:

```python
with torch.no_grad():
    model.p1.copy_(torch.ones(2))
print(model.p1.data)  # tensor([1., 1.])

try:
    model.p1 = torch.zeros(2)
except TypeError as e:
    print(e)
# cannot assign 'torch.FloatTensor' as parameter 'p1' (torch.nn.Parameter or None expected)
```

### Buffers

You make one with `self.register_buffer("name", tensor)`. After that you use it as `self.name`.

**A buffer can change, but your code changes it, not the optimizer.** `BatchNorm` is the standard example. Its running mean is a buffer that it updates on every forward pass in train mode:

```python
bn = nn.BatchNorm1d(3)
print([n for n, _ in bn.named_parameters()])  # ['weight', 'bias']
print([n for n, _ in bn.named_buffers()])     # ['running_mean', 'running_var', 'num_batches_tracked']

xb = torch.randn(64, 3) + 5.0  # data with mean around 5

bn.train()
bn(xb)
print(bn.running_mean)  # tensor([0.4969, 0.5156, 0.5140])   moved from 0

bn.eval()
bn(xb)
print(bn.running_mean)  # tensor([0.4969, 0.5156, 0.5140])   eval mode does not update it
```

The mean went from 0 to about 0.5 because each update is `0.9 * old + 0.1 * batch_mean`, and the batch mean is near 5.

Updating your own buffer works in place or by assigning a new tensor. Either way it stays a buffer:

```python
model.c1.add_(1)         # in place
model.c1 = model.c1 + 1  # assign a new tensor
print([n for n, _ in model.named_buffers()], model.c1)
# ['c1'] tensor([2., 2.])

model.c1 = torch.zeros(2)  # undo
```

**`persistent=False`** makes a buffer that moves with the model but is not saved. Use it for things you can rebuild from the constructor arguments, like a mask. It keeps checkpoints small, and loading does not break when the mask size changes.

```python
class WithMask(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("mask", torch.tril(torch.ones(n, n)), persistent=False)


wm = WithMask()
print([n for n, _ in wm.named_buffers()])  # ['steps', 'mask']
print(list(wm.state_dict().keys()))        # ['steps']
```

### Modules

When you assign something to `self`, the module looks at its type:

```text
self.x = nn.Linear(...)        -> remembered as an inner module
self.x = nn.Parameter(...)     -> remembered as a parameter
self.register_buffer("x", t)   -> remembered as a buffer
self.x = torch.ones(2)         -> ordinary Python attribute, not remembered
```

"Remembered" is what makes the rest work. One call on the outer model reaches everything inside it:

```python
net = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 1))

print(len(list(net.parameters())))  # 6   (2 per Linear, 2 for BatchNorm)

print(list(net.state_dict().keys()))
# ['0.weight', '0.bias', '1.weight', '1.bias', '1.running_mean', '1.running_var', '1.num_batches_tracked', '3.weight', '3.bias']

print(net.training, net[1].training)  # True True
net.eval()
print(net.training, net[1].training)  # False False

net = net.double()  # .to("cuda") reaches everything the same way
print(net[0].weight.dtype, net[1].running_mean.dtype)  # torch.float64 torch.float64
```

A module does not train anything by itself. Training is done outside it, by `loss.backward()` and `optimizer.step()`.

### Saving and loading

Save the `state_dict`, then load it into a model built the same way:

```python
torch.save(model.state_dict(), "core.pt")

m = Core()
print(m.load_state_dict(torch.load("core.pt")))
# <All keys matched successfully>
```

Loading is strict by default. Every parameter and saved buffer must be in the file:

```python
sd = torch.load("core.pt")
sd.pop("c1")

try:
    m.load_state_dict(sd)
except RuntimeError as e:
    print(e)
# Error(s) in loading state_dict for Core:
# 	Missing key(s) in state_dict: "c1".

print(m.load_state_dict(sd, strict=False))
# _IncompatibleKeys(missing_keys=['c1'], unexpected_keys=[])
```

---

## Lightning

A `LightningModule` is an `nn.Module`, so parameters and buffers are made in exactly the same way. The difference is that the `Trainer` moves and saves them for you.

```python
import lightning as L
from torch.utils.data import DataLoader, TensorDataset


class LitCore(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(2, 1)                         # parameters
        self.register_buffer("loss_avg", torch.zeros(()))  # buffer

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = nn.functional.mse_loss(self.net(x), y)
        self.loss_avg.mul_(0.9).add_(0.1 * loss.detach())  # buffer: updated by our code
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


data = TensorDataset(torch.randn(64, 2), torch.randn(64, 1))
lit = LitCore()
trainer = L.Trainer(
    max_epochs=1,
    logger=False,
    enable_checkpointing=False,
    enable_progress_bar=False,
    enable_model_summary=False,
)
trainer.fit(lit, DataLoader(data, batch_size=16))

trainer.save_checkpoint("lit.ckpt")
ckpt = torch.load("lit.ckpt", weights_only=False)
print(list(ckpt["state_dict"].keys()))
# ['loss_avg', 'net.weight', 'net.bias']
```

- There is no `.to(device)`. The `Trainer` moves the module, with its parameters and buffers.
- A tensor you create inside a step is not moved by anyone. Create it on `self.device`, for example `torch.randn(2, device=self.device)`.
- `loss.detach()` matters. Without it the buffer keeps the autograd graph of every step and memory grows.

| PyTorch | Lightning |
|---|---|
| `model.to(device)` | done by the `Trainer` (`accelerator`, `devices`) |
| `torch.randn(..., device=device)` | `torch.randn(..., device=self.device)` |
| `model.train()` / `model.eval()` | done by the `Trainer` around the train and validation loops |
| `torch.save(model.state_dict(), path)` | `ModelCheckpoint` or `trainer.save_checkpoint(path)`, stored under the `"state_dict"` key |
| `torch.optim.SGD(model.parameters(), ...)` | return it from `configure_optimizers`, built from `self.parameters()` |

---

## Gotcha: a plain tensor is never trained

`requires_grad=True` is not enough to make a tensor learn. `t1` has it, and it even gets a gradient, but its value never changes:

```python
m = Core()
opt = torch.optim.SGD(m.parameters(), lr=0.1)

m(x).sum().backward()
print(m.t1.grad)  # tensor([4., 4.])                       it has a gradient...

opt.step()
print(m.t1)       # tensor([1., 1.], requires_grad=True)   ...but the value did not change

print([n for n, _ in m.named_parameters()])
# ['p1', 'l1.weight', 'l1.bias']
```

`backward()` fills in gradients. `step()` is what changes values, and it only changes the tensors the optimizer was given. That was `m.parameters()`, and `t1` is not in it.

There is no error. When a new weight does not seem to learn, print `named_parameters()` and check it is listed. The fix is `nn.Parameter(...)`.

---

## Gotcha: a plain tensor is not moved or saved

```python
m = Core().double()
print(m.p1.dtype, m.c1.dtype, m.t1.dtype)
# torch.float64 torch.float64 torch.float32

print("t1" in m.state_dict())  # False
```

`.double()` is used here because it shows the problem without a GPU. `.to("cuda")` behaves the same: `t1` stays on the CPU.

- **Not moved** gives a loud error: `Expected all tensors to be on the same device`.
- **Not saved** is silent. After loading a checkpoint the tensor is back at its starting value.

The fix is `register_buffer`.

---

## Gotcha: layers in a Python list are not found

The module only checks the type of what you assign. A Python `list` is not a module, so the layers inside it are missed:

```python
class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(2, 2) for _ in range(3)]


class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(3))


print(len(list(Bad().parameters())), len(list(Good().parameters())))  # 0 6
```

`Bad` still runs a forward pass, but its layers are not trained, not saved and not moved.

| Instead of | Use |
|---|---|
| `list` / `dict` of modules | `nn.ModuleList` / `nn.ModuleDict` |
| `list` / `dict` of parameters | `nn.ParameterList` / `nn.ParameterDict` |

---

## Gotcha: a frozen BatchNorm still changes

Freezing only stops parameters. The running mean and variance are buffers, and they keep updating as long as the layer is in train mode:

```python
bn = nn.BatchNorm1d(3)
bn.requires_grad_(False)  # "frozen"

bn(torch.randn(64, 3) + 5.0)
print(bn.running_mean)  # tensor([0.5182, 0.5072, 0.5263])   changed anyway

bn.eval()
bn(torch.randn(64, 3) + 5.0)
print(bn.running_mean)  # tensor([0.5182, 0.5072, 0.5263])   now it stays
```

When you freeze part of a model, also call `.eval()` on that part.

> [!WARNING]
> `model.train()` puts every inner module back in train mode, including the frozen part. Call `.eval()` on it again after each `model.train()`.

---

## More gotchas

- **Forgetting `super().__init__()`.** Assigning a layer before it raises `AttributeError: cannot assign module before Module.__init__() call`. Call it first in `__init__`.
- **`eval()` does not turn off gradients.** It only switches layer behaviour (Dropout, BatchNorm). For inference use both `model.eval()` and `torch.no_grad()`.
- **Changing a parameter inside `forward()`.** In-place edits break autograd (`a leaf Variable that requires grad is being used in an in-place operation`). If the model updates a value itself, that value should be a buffer.
- **Creating the optimizer too early.** The optimizer keeps the tensors it was given when it was created. Parameters you add or replace later are not in it. Create the optimizer last.
- **Turning an attribute into a buffer breaks old checkpoints.** The new key is missing from the old file, so strict loading fails. Load with `strict=False`, or register the buffer with `persistent=False`.
