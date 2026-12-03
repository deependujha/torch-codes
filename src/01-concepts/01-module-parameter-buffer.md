# Module vs Parameter vs Buffer

A model is made of three kinds of things: **modules** (computation and ownership), **parameters** (state the optimizer learns) and **buffers** (state that is saved and moved, but not learned).

```python
class Core(nn.Module):                               # module: owns everything below
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 2)                    # submodule
        self.p1 = nn.Parameter(torch.ones(2))        # parameter: optimized
        self.register_buffer("c1", torch.zeros(2))   # buffer: not optimized
```

---

## Why

PyTorch keeps computation, state and optimization apart on purpose:

- A **module** defines the computation and owns the state.
- A **parameter** is state that gradient descent changes.
- A **buffer** is state that your own code changes (or nothing changes).
- The **optimizer** lives outside the model and only knows about the tensors it was handed, normally `model.parameters()`.

Whether a tensor is a parameter, a buffer or a plain attribute decides four things:

| | Parameter | Buffer | Plain tensor attribute |
|---|---|---|---|
| In `model.parameters()` (the optimizer sees it) | yes | no | no |
| `requires_grad` by default | `True` | `False` | whatever you set |
| In `state_dict()` (saved in checkpoints) | yes | yes, unless `persistent=False` | no |
| Follows `model.to(...)`, `.cuda()`, `.double()` | yes | yes | no |

A plain tensor attribute gets none of this, and nothing warns you. Most of the bugs on this page come from that last column.

One question per kind is enough to choose:

```text
Is the optimizer allowed to change it?                    -> nn.Parameter
Should it be saved and moved with the model, no gradient? -> register_buffer
Does it define structure or computation?                  -> nn.Module
```

---

## PyTorch

Uses the [setup](./intro.md#setup-used-by-the-snippets) from the section intro.

### Looking inside a model

```python
print(model)
# Core(
#   (l1): Linear(in_features=2, out_features=2, bias=True)
# )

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

- `print(model)` lists **submodules** only. Parameters and buffers held directly by the module (`p1`, `c1`) do not show up.
- `named_parameters()` and `named_buffers()` recurse into submodules, which is where the dotted names (`l1.weight`) come from.
- `state_dict()` is parameters plus buffers. `t1` is in none of the three.

### `nn.Parameter`

A `Parameter` is a `torch.Tensor` subclass that marks the tensor as learnable. Assigning one to an attribute of a module registers it.

```python
print(type(model.p1), isinstance(model.p1, torch.Tensor))
# <class 'torch.nn.parameter.Parameter'> True
```

`requires_grad=True` alone is not enough. `t1` has it, gets a gradient, and is still never updated, because the optimizer was built from `model.parameters()` and `t1` is not in there:

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

loss = model(x).sum()
loss.backward()

print(model.p1.grad)  # tensor([-0.7747,  0.1025])
print(model.t1.grad)  # tensor([4., 4.])    autograd tracked it...
print(model.c1.grad)  # None                buffers get no gradient

optimizer.step()

print(model.p1)
# Parameter containing:
# tensor([1.0775, 0.9897], requires_grad=True)
print(model.t1)
# tensor([1., 1.], requires_grad=True)       ...but nothing updated it
```

Autograd and the optimizer are separate: `backward()` fills `.grad` on every tensor with `requires_grad=True`, and `step()` only touches the tensors the optimizer holds.

**Freezing** a parameter turns off its gradient. It stays a parameter and it is still saved:

```python
model.l1.requires_grad_(False)

print([(n, p.requires_grad) for n, p in model.named_parameters()])
# [('p1', True), ('l1.weight', False), ('l1.bias', False)]

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(total, trainable)  # 8 2

print(list(model.state_dict().keys()))
# ['p1', 'c1', 'l1.weight', 'l1.bias']

model.l1.requires_grad_(True)  # undo
```

### Buffers (`register_buffer`)

A buffer is a tensor that belongs to the model but is not learned: BatchNorm running statistics, attention masks, positional encodings, step counters, EMA values.

It follows the model wherever it goes. `.double()` is used here because it shows the effect without a GPU. `.to("cuda")` behaves the same way:

```python
m = Core().double()
print(m.p1.dtype, m.c1.dtype, m.t1.dtype)
# torch.float64 torch.float64 torch.float32
```

The parameter and the buffer were converted. The plain tensor `t1` was left behind. With a device instead of a dtype, that is the classic `Expected all tensors to be on the same device` error.

**Buffers can change during training.** They are changed by code, not by gradients. `BatchNorm` keeps its running statistics in buffers and updates them on every forward pass in train mode:

```python
bn = nn.BatchNorm1d(3)
print([n for n, _ in bn.named_parameters()])  # ['weight', 'bias']
print([n for n, _ in bn.named_buffers()])     # ['running_mean', 'running_var', 'num_batches_tracked']

xb = torch.randn(64, 3) + 5.0  # data with mean around 5

bn.train()
with torch.no_grad():  # no gradients anywhere, the buffers still update
    bn(xb)
print(bn.running_mean, bn.num_batches_tracked)
# tensor([0.5036, 0.4996, 0.4894]) tensor(1)

bn.eval()
with torch.no_grad():
    bn(xb)
print(bn.running_mean, bn.num_batches_tracked)
# tensor([0.5036, 0.4996, 0.4894]) tensor(1)      frozen in eval mode
```

`running_mean` moved from 0 to about 0.5 because the update is `0.9 * old + 0.1 * batch_mean`, with a batch mean near 5.

**`persistent=False`** keeps a buffer out of the `state_dict`. It still moves with the model. Use it for things that can be rebuilt from the constructor arguments, like a causal mask, so they do not bloat checkpoints or break loading when their size changes:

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

**Updating a buffer.** Both forms keep it registered:

```python
model.c1.add_(1)         # in place
model.c1 = model.c1 + 1  # reassigning a tensor to a buffer name keeps it a buffer
print([n for n, _ in model.named_buffers()], model.c1)
# ['c1'] tensor([2., 2.])

model.c1 = torch.zeros(2)  # undo
```

A parameter name is stricter. Assigning a plain tensor to it is an error, not a silent downgrade:

```python
try:
    model.p1 = torch.zeros(2)
except TypeError as e:
    print(e)
# cannot assign 'torch.FloatTensor' as parameter 'p1' (torch.nn.Parameter or None expected)
```

To overwrite a parameter's values, write into it under `torch.no_grad()`: `model.p1.copy_(new_values)`.

### `nn.Module`

A module is the unit of composition. It:

- defines `forward()`, the computation;
- **registers** parameters, buffers and submodules;
- recurses over them for `.to()`, `.train()` / `.eval()`, `state_dict()`, `parameters()`, `modules()`.

It does **not** train anything. Training happens outside, with `loss.backward()` and `optimizer.step()`.

**How registration works.** `nn.Module.__setattr__` looks at the type of the value being assigned and files it in one of three dicts. Anything else becomes an ordinary Python attribute:

```python
print(model._parameters.keys())  # dict_keys(['p1'])
print(model._buffers.keys())     # dict_keys(['c1'])
print(model._modules.keys())     # dict_keys(['l1'])
print("t1" in model.__dict__, "p1" in model.__dict__)  # True False
```

This is why `super().__init__()` must run first (it creates those dicts), and why a tensor is never registered automatically: only `nn.Parameter` and `nn.Module` values are recognised, and buffers need the explicit `register_buffer` call.

**Containers.** The type check only sees the attribute itself. A Python `list` of layers is just a list, so the layers inside it are invisible:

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

| Instead of | Use |
|---|---|
| `list` / `dict` of modules | `nn.ModuleList` / `nn.ModuleDict` |
| `list` / `dict` of parameters | `nn.ParameterList` / `nn.ParameterDict` |

**Recursion.** Every method that walks the model goes through the registered submodules:

```python
net = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 1))

print([type(m).__name__ for m in net.modules()])   # includes net itself
# ['Sequential', 'Linear', 'BatchNorm1d', 'ReLU', 'Linear']
print([type(m).__name__ for m in net.children()])  # direct children only
# ['Linear', 'BatchNorm1d', 'ReLU', 'Linear']

print(net.training, net[1].training)  # True True
net.eval()
print(net.training, net[1].training)  # False False

print(list(net.state_dict().keys()))
# ['0.weight', '0.bias', '1.weight', '1.bias', '1.running_mean', '1.running_var', '1.num_batches_tracked', '3.weight', '3.bias']
```

**Saving and loading.** `state_dict()` is the checkpoint. Loading is strict by default: every parameter and persistent buffer must be present.

```python
torch.save(model.state_dict(), "core.pt")

m = Core()
print(m.load_state_dict(torch.load("core.pt")))
# <All keys matched successfully>

sd = torch.load("core.pt")
sd.pop("c1")
print(m.load_state_dict(sd, strict=False))
# _IncompatibleKeys(missing_keys=['c1'], unexpected_keys=[])
```

With the default `strict=True`, the second load raises `RuntimeError: ... Missing key(s) in state_dict: "c1"`. So turning a plain attribute into a buffer (or the reverse) changes the checkpoint format. Old checkpoints then need `strict=False`, or `persistent=False` on the new buffer.

### Side by side

| | Learnable | Gets gradients | Optimizer sees it | Saved | Moves with `.to()` |
|---|---|---|---|---|---|
| Parameter | yes | yes | yes | yes | yes |
| Buffer | no | no | no | yes (unless `persistent=False`) | yes |
| Plain tensor | no | if `requires_grad=True` | no | no | no |
| Module | through its contents | | | through its contents | through its contents |

---

## Lightning

A `LightningModule` **is** an `nn.Module`, so parameters, buffers and submodules are registered in exactly the same way. What changes is who moves and saves them.

```python
import lightning as L
from torch.utils.data import DataLoader, TensorDataset


class LitCore(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(2, 1)
        self.register_buffer("loss_ema", torch.zeros(()))

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = nn.functional.mse_loss(self.net(x), y)
        self.loss_ema.mul_(0.9).add_(0.1 * loss.detach())  # buffer: updated by code
        noise = torch.randn(2, device=self.device)         # new tensors: create them on self.device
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
# ['loss_ema', 'net.weight', 'net.bias']
```

- There is no `.to(device)` anywhere. The `Trainer` moves the module, and with it every parameter and buffer, to the right device. A plain tensor attribute is still left behind, exactly as in PyTorch.
- Tensors created inside a step are not attributes, so nothing moves them. Create them on `self.device`, or with `torch.zeros_like(x)` and friends.
- The checkpoint's `state_dict` is the module's `state_dict()`: parameters and persistent buffers. `loss_ema` is in it.
- `.detach()` on the loss matters. Without it the buffer would hold on to the autograd graph of every step.

| PyTorch | Lightning |
|---|---|
| `model.to(device)` | done by the `Trainer` (`accelerator`, `devices`) |
| `torch.randn(..., device=device)` | `torch.randn(..., device=self.device)` |
| `model.train()` / `model.eval()` | done by the `Trainer` around the train and validation loops |
| `torch.save(model.state_dict(), path)` | `ModelCheckpoint` or `trainer.save_checkpoint(path)`, under the `"state_dict"` key |
| `torch.optim.SGD(model.parameters(), ...)` | return it from `configure_optimizers`, built from `self.parameters()` |

---

## Gotchas

- **Plain tensor instead of `nn.Parameter`.** The optimizer never sees it, so it is never trained. No error. Check `[n for n, _ in model.named_parameters()]` when a new weight does not seem to learn.
- **Plain tensor instead of a buffer.** It stays on the CPU when the model moves, and it is missing from checkpoints. The first shows up as a device mismatch error. The second is silent: the value is reset to its initial one after loading.
- **Modules or parameters in a Python `list` or `dict`.** Not registered. Use `nn.ModuleList`, `nn.ModuleDict`, `nn.ParameterList`, `nn.ParameterDict`.
- **Assigning attributes before `super().__init__()`.** Raises `AttributeError: cannot assign module before Module.__init__() call`.
- **`eval()` is not `no_grad()`.** `train()` / `eval()` switch layer behaviour: whether Dropout drops, and whether BatchNorm uses and updates its buffers. They do not touch `requires_grad`, and gradients are still computed in eval mode. For inference use both `model.eval()` and `torch.no_grad()` (or `torch.inference_mode()`).
- **Freezing does not freeze BatchNorm statistics.** `requires_grad_(False)` stops `weight` and `bias` from learning. The running mean and variance are buffers and keep updating as long as the layer is in train mode. Call `.eval()` on the frozen part as well.
- **Changing parameters inside `forward()`.** Parameters are for the optimizer to change. In-place edits in `forward()` break autograd (`a leaf Variable that requires grad is being used in an in-place operation`). State that the model updates itself belongs in a buffer.
- **Building the optimizer before the model is final.** The optimizer holds the tensors it was given at construction. Parameters added later, or replaced by a new `nn.Parameter` object, are not in it. Create the optimizer last.

> [!TIP]
> Parameter means optimized state. Buffer means persistent state. Module means computation plus ownership. Checkpointing, device placement, DDP and `torch.compile` all rely on things being registered as the right one.
