# train vs eval vs no_grad vs inference_mode

These four look related but they are two separate switches:

- `model.train()` / `model.eval()` change **how layers behave** (Dropout, BatchNorm). They do nothing to gradients.
- `torch.no_grad()` / `torch.inference_mode()` turn **gradients off**. They do nothing to layers.

For validation and inference you want both:

```python
model.eval()
with torch.inference_mode():
    out = model(x)
```

| | Dropout / BatchNorm | Gradients | Output can be used for training later |
|---|---|---|---|
| `model.train()` | training behaviour | not changed | |
| `model.eval()` | inference behaviour | not changed | |
| `torch.no_grad()` | not changed | off | yes |
| `torch.inference_mode()` | not changed | off, a bit faster | no |

---

## Setup

```python
import torch
from torch import nn

torch.manual_seed(0)

net = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 2))
x = torch.randn(16, 4)
```

Everything runs on CPU.

---

## PyTorch

### `model.train()` and `model.eval()`

They only set a flag, `training`, on the model and on every module inside it. A new model starts in train mode.

```python
print(net.training, net[1].training, net[2].training)  # True True True
net.eval()
print(net.training, net[1].training, net[2].training)  # False False False
net.train()
print(net.training, net[1].training, net[2].training)  # True True True
```

`model.eval()` is the same as `model.train(False)`.

Most layers ignore the flag. The two that matter are Dropout and BatchNorm.

**Dropout** drops values in train mode and does nothing in eval mode:

```python
drop = nn.Dropout(0.5)
ones = torch.ones(8)

drop.train()
print(drop(ones))  # tensor([2., 2., 0., 0., 2., 2., 0., 2.])
drop.eval()
print(drop(ones))  # tensor([1., 1., 1., 1., 1., 1., 1., 1.])
```

The kept values are 2, not 1. Dropout scales them by `1 / (1 - p)` so the average stays the same.

**BatchNorm** has two jobs that depend on the flag:

| | Normalizes with | Updates its running mean / variance |
|---|---|---|
| train mode | the mean and variance of the current batch | yes |
| eval mode | the saved running mean and variance | no |

```python
bn = nn.BatchNorm1d(3)
xb = torch.randn(64, 3) + 5.0  # data with mean around 5

bn.train()
out = bn(xb)
print(out.mean(dim=0))  # tensor([2.1607e-07, 1.7881e-07, 1.4901e-07], ...)   about 0
print(bn.running_mean)  # tensor([0.4867, 0.5100, 0.5022])                    updated

bn.eval()
out = bn(xb)
print(out.mean(dim=0))  # tensor([4.3964, 4.5384, 4.5550], ...)
print(bn.running_mean)  # tensor([0.4867, 0.5100, 0.5022])                    not updated
```

- In train mode the output mean is 0, because the batch is normalized with its own mean.
- In eval mode the layer subtracts the running mean. After one batch that is only about 0.5 (each update is `0.9 * old + 0.1 * batch_mean`), so the output mean is about 4.5. It takes many training batches for the running values to match the data.

**Eval mode does not turn gradients off:**

```python
net.eval()
out = net(x)
print(out.requires_grad)  # True
net.train()
```

The graph is still built and memory is still used for it. That is the job of the next two.

### `torch.no_grad()`

Inside the block nothing is recorded for `backward()`. Results have `requires_grad=False`. This saves memory and time.

```python
with torch.no_grad():
    out = net(x)
print(out.requires_grad, out.grad_fn)  # False None
```

It also works as a decorator:

```python
@torch.no_grad()
def predict(inp):
    return net(inp)


print(predict(x).requires_grad)  # False
```

### `torch.inference_mode()`

Same idea as `no_grad`, with more bookkeeping switched off, so it is a bit faster. The price is that the tensors it makes are marked as **inference tensors** and can never be used for training.

```python
with torch.inference_mode():
    out_inf = net(x)
with torch.no_grad():
    out_ng = net(x)

print(out_inf.requires_grad, out_inf.is_inference())  # False True
print(out_ng.requires_grad, out_ng.is_inference())    # False False
```

It also works as a decorator: `@torch.inference_mode()`.

### Which one to use

```text
Validation, testing, prediction, serving         -> model.eval() + torch.inference_mode()
The output is fed into something you train later -> model.eval() + torch.no_grad()
```

The usual case for `no_grad` is a frozen backbone: its features are computed without gradients and then go into a head that is trained. See [the gotcha below](#gotcha-inference-tensors-cannot-be-used-for-training).

If `inference_mode` gives you errors you cannot easily fix, use `no_grad`. The speed difference is small.

### A full loop

```python
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(256, 4)
y = (X.sum(dim=1) > 0).long()
train_loader = DataLoader(TensorDataset(X[:192], y[:192]), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X[192:], y[192:]), batch_size=64)

net = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 2))
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    net.train()  # every epoch, because validation below switches to eval
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(net(xb), yb)
        loss.backward()
        optimizer.step()

    net.eval()
    correct = 0
    with torch.inference_mode():
        for xb, yb in val_loader:
            correct += (net(xb).argmax(dim=1) == yb).sum().item()
    print(epoch, correct / 64)
# 0 0.890625
# 1 0.9375
# 2 0.953125
```

---

## Lightning

The `Trainer` sets both switches for you. This module prints them:

```python
import lightning as L


class LitModes(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 2))

    def show(self, name):
        print(name, self.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled())

    def training_step(self, batch, batch_idx):
        x, y = batch
        if batch_idx == 0:
            self.show("train")
        return nn.functional.cross_entropy(self.net(x), y)

    def validation_step(self, batch, batch_idx):
        if batch_idx == 0:
            self.show("val  ")

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


quiet = dict(logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
lit = LitModes()

#                                      training  grad   inference_mode
trainer = L.Trainer(max_epochs=1, num_sanity_val_steps=0, **quiet)
trainer.fit(lit, train_loader, val_loader)
# train True True False
# val   False False False

trainer.validate(lit, val_loader, verbose=False)
# val   False False True

trainer = L.Trainer(inference_mode=False, **quiet)
trainer.validate(lit, val_loader, verbose=False)
# val   False False False
```

- There is no `train()`, `eval()`, `no_grad()` or `inference_mode()` in your code.
- `trainer.validate`, `trainer.test` and `trainer.predict` run under `inference_mode`.
- Validation that runs **inside `fit`** uses `no_grad` instead (checked on Lightning 2.6).
- `L.Trainer(inference_mode=False)` makes everything use `no_grad`. Use it when a validation or test step needs gradients turned back on with `torch.enable_grad()`, which does not work inside inference mode.

| PyTorch | Lightning |
|---|---|
| `model.train()` before the training batches | done by the `Trainer` |
| `model.eval()` before validation | done by the `Trainer` |
| `with torch.inference_mode():` | done by the `Trainer`, on by default |
| `with torch.no_grad():` | `L.Trainer(inference_mode=False)` |

---

## Gotcha: `no_grad` without `eval()`

`no_grad` does not put layers in inference behaviour. In train mode Dropout still drops, and BatchNorm still updates its running mean, even though no gradients exist:

```python
bn = nn.BatchNorm1d(3)
drop = nn.Dropout(0.5)

with torch.no_grad():  # both layers are still in train mode
    bn(torch.randn(64, 3) + 5.0)
    print(drop(torch.ones(8)))  # tensor([2., 0., 2., 0., 0., 0., 0., 2.])

print(bn.running_mean, bn.num_batches_tracked)
# tensor([0.5128, 0.5267, 0.5004]) tensor(1)
```

Nothing errors. You get noisy predictions, and validation data ends up in the BatchNorm statistics of the model. `inference_mode` behaves the same way.

---

## Gotcha: inference tensors cannot be used for training

A tensor made under `no_grad` can go into a trainable layer. One made under `inference_mode` cannot. Using `out_ng` and `out_inf` from above:

```python
head = nn.Linear(2, 1)

head(out_ng).sum().backward()  # fine
print(head.weight.grad is not None)  # True

try:
    head(out_inf).sum().backward()
except RuntimeError as e:
    print(e)
# Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode
# in computation tracked by autograd. To work around this, you can make a clone to get a normal tensor
# and use it in autograd, or use `torch.no_grad()` instead of `torch.inference_mode()`.
```

Two more things are blocked outside the block:

```python
try:
    out_inf.requires_grad_(True)
except RuntimeError as e:
    print(e)
# Setting requires_grad=True on inference tensor outside InferenceMode is not allowed.

try:
    out_inf.add_(1)
except RuntimeError as e:
    print(e)
# Inplace update to inference tensor outside InferenceMode is not allowed.You can make a clone
# to get a normal tensor before doing inplace update. ...
```

Reading it, or doing math that needs no gradient (`argmax`, metrics, `.item()`), is fine.

The fix is `clone()` outside the block, or `no_grad` in the first place:

```python
fixed = out_inf.clone()
print(fixed.is_inference())  # False
head(fixed).sum().backward()  # fine
```

---

## Gotcha: a frozen BatchNorm still changes

Freezing with `requires_grad_(False)` only stops the weight and bias from learning. The running mean and variance are [buffers](./01-module-parameter-buffer.md), and they keep updating as long as the layer is in train mode:

```python
bn = nn.BatchNorm1d(3)
bn.requires_grad_(False)  # "frozen"

bn(torch.randn(64, 3) + 5.0)
print(bn.running_mean)  # tensor([0.4871, 0.4958, 0.4969])   changed anyway

bn.eval()
bn(torch.randn(64, 3) + 5.0)
print(bn.running_mean)  # tensor([0.4871, 0.4958, 0.4969])   now it stays
```

So a frozen part of a model needs `.eval()` as well. But `model.train()` puts every inner module back in train mode, so you have to call it again each time:

```python
model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Linear(3, 2))
model[1].requires_grad_(False).eval()
print(model[1].training)  # False

model.train()             # start of the next epoch
print(model[1].training)  # True    the frozen layer is back in train mode

model[1].eval()           # call it again after every model.train()
print(model.training, model[1].training)  # True False
```

> [!NOTE]
> Lightning keeps this for you. A module you put in eval mode before `fit` is still in eval mode during training steps, also after a validation run (checked on Lightning 2.6).

---

## More gotchas

- **Forgetting `model.train()` after validation.** The model stays in eval mode for the rest of training: no dropout, and BatchNorm stops updating. No error, just worse training. Call `model.train()` at the start of every epoch.
- **BatchNorm with a batch of 1 in train mode.** Raises `ValueError: Expected more than 1 value per channel when training`, because one sample has no variance. In eval mode a batch of 1 is fine. Seeing this error at inference time means `eval()` was forgotten.
- **`requires_grad_(False)` is a third, different thing.** It freezes specific parameters for good, while the rest of the model still trains. `no_grad` turns gradients off for everything inside a block. See [freezing](./01-module-parameter-buffer.md#parameters).
