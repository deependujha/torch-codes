# Hooks

A hook is a function you attach to a module or a tensor. PyTorch calls it for you at a fixed moment: before or after the forward pass, during the backward pass, or when a `state_dict` is saved or loaded.

Use hooks to look at (or change) values inside a model without editing the model's code: print shapes, grab the output of a middle layer, watch gradients, fix old checkpoints.

```python
handle = layer.register_forward_hook(lambda module, args, output: print(output.shape))
model(x)         # the hook runs when `layer` runs
handle.remove()  # stop it
```

All hooks at a glance. "Return" is what the hook may return to replace a value. Returning nothing changes nothing.

| On | Method | Runs | Hook arguments | Return |
|---|---|---|---|---|
| Module | `register_forward_pre_hook` | before `forward` | `module, args` | new `args` |
| Module | `register_forward_hook` | after `forward` | `module, args, output` | new `output` |
| Module | `register_full_backward_pre_hook` | backward, before the module's gradients are computed | `module, grad_output` | new `grad_output` |
| Module | `register_full_backward_hook` | backward, after the module's gradients are computed | `module, grad_input, grad_output` | new `grad_input` |
| Tensor | `register_hook` | every time a gradient for the tensor is computed | `grad` | new `grad` |
| Tensor | `register_post_accumulate_grad_hook` | after the gradient is added into `.grad` | `tensor` | |
| Module | `register_state_dict_pre_hook` | before `state_dict()` | `module, prefix, keep_vars` | |
| Module | `register_state_dict_post_hook` | after `state_dict()` | `module, state_dict, prefix, local_metadata` | |
| Module | `register_load_state_dict_pre_hook` | before `load_state_dict()` | `module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs` | |
| Module | `register_load_state_dict_post_hook` | after `load_state_dict()` | `module, incompatible_keys` | |

---

## Setup

```python
import torch
from torch import nn

torch.manual_seed(0)

net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
x = torch.randn(3, 4)
```

Everything runs on CPU.

---

## PyTorch

### Listing the hooks

Every hook method starts with `register` and ends with `hook`, so you can list them:

```python
def hook_names(obj):
    return [n for n in dir(obj) if n.startswith("register") and n.endswith("hook")]


print(hook_names(torch.ones(1)))
# ['register_hook', 'register_post_accumulate_grad_hook']

print(hook_names(net))
# ['register_backward_hook', 'register_forward_hook', 'register_forward_pre_hook',
#  'register_full_backward_hook', 'register_full_backward_pre_hook',
#  'register_load_state_dict_post_hook', 'register_load_state_dict_pre_hook',
#  'register_state_dict_post_hook', 'register_state_dict_pre_hook']
```

`register_backward_hook` is the old, deprecated version of `register_full_backward_hook`. Do not use it.

### Handles: adding and removing

Every `register_...` call returns a handle. The hook stays on until you call `handle.remove()`. A handle also works with `with`, which removes it at the end of the block:

```python
def say_hi(module, args, output):
    print("hi from", type(module).__name__)


handle = net[0].register_forward_hook(say_hi)
net(x)  # hi from Linear
handle.remove()
net(x)  # prints nothing

with net[0].register_forward_hook(say_hi):
    net(x)  # hi from Linear
net(x)      # prints nothing
```

### Forward hooks

**`register_forward_pre_hook`** runs before the module's `forward`. `args` is a tuple of the positional inputs.

```python
def pre(module, args):
    print(type(module).__name__, "got", tuple(args[0].shape))


h = net[0].register_forward_pre_hook(pre)
net(x)  # Linear got (3, 4)
h.remove()
```

Return a tuple to replace the input:

```python
lin = nn.Linear(2, 1, bias=False)
with torch.no_grad():
    lin.weight.fill_(1.0)
inp = torch.tensor([[1.0, 2.0]])

print(lin(inp))  # tensor([[3.]], grad_fn=<MmBackward0>)

h = lin.register_forward_pre_hook(lambda module, args: (args[0] * 2,))
print(lin(inp))  # tensor([[6.]], grad_fn=<MmBackward0>)
h.remove()
```

**`register_forward_hook`** runs after `forward` and also gets the output. Putting one on every layer prints the shape at each step:

```python
def post(module, args, output):
    print(type(module).__name__, tuple(args[0].shape), "->", tuple(output.shape))


handles = [m.register_forward_hook(post) for m in net]
net(x)
# Linear (3, 4) -> (3, 8)
# ReLU (3, 8) -> (3, 8)
# Linear (3, 8) -> (3, 2)
for h in handles:
    h.remove()
```

Return a value to replace the output:

```python
h = lin.register_forward_hook(lambda module, args, output: torch.zeros_like(output))
print(lin(inp))  # tensor([[0.]])
h.remove()
```

**Getting the output of a middle layer.** This is the most common use: store the output in a dict.

```python
features = {}


def save_to(name):
    def hook(module, args, output):
        features[name] = output.detach()
    return hook


h = net[1].register_forward_hook(save_to("relu"))
net(x)
h.remove()

print(features["relu"].shape, features["relu"].requires_grad)
# torch.Size([3, 8]) False
```

**Keyword arguments.** By default a hook only sees positional inputs. Pass `with_kwargs=True` and the hook gets `kwargs` as well:

```python
def with_kw(module, args, kwargs, output):
    print(len(args), kwargs.keys())


mha = nn.MultiheadAttention(4, 2, batch_first=True)
h = mha.register_forward_hook(with_kw, with_kwargs=True)
q = torch.randn(1, 3, 4)
mha(q, q, q, need_weights=False)  # 3 dict_keys(['need_weights'])
h.remove()
```

Other options: `prepend=True` runs this hook before the ones already registered, and `always_call=True` (forward hook only) runs it even when `forward` raises an error.

### Backward hooks

During `backward()`, gradients flow from the loss back to the input, one layer at a time. Each layer receives the gradient of the loss with respect to its **output**, and produces the gradient with respect to its **input**, which is handed to the layer before it.

```text
forward:    x ──> [ layer ] ──> y

backward:   grad_input <── [ layer ] <── grad_output
            (dLoss/dx)                   (dLoss/dy)
```

- `register_full_backward_pre_hook` gets `grad_output` only, before the layer's gradients are computed.
- `register_full_backward_hook` gets both, after they are computed.

Both are tuples, because a module can have several inputs and outputs.

```python
def bpre(module, grad_output):
    print("pre :", type(module).__name__, [tuple(g.shape) for g in grad_output])


def bfull(module, grad_input, grad_output):
    print(
        "full:",
        type(module).__name__,
        [None if g is None else tuple(g.shape) for g in grad_input],
        [tuple(g.shape) for g in grad_output],
    )


hs = []
for m in net:
    hs.append(m.register_full_backward_pre_hook(bpre))
    hs.append(m.register_full_backward_hook(bfull))

net(x).sum().backward()
# pre : Linear [(3, 2)]
# full: Linear [(3, 8)] [(3, 2)]
# pre : ReLU [(3, 8)]
# full: ReLU [(3, 8)] [(3, 8)]
# pre : Linear [(3, 8)]
# full: Linear [None] [(3, 8)]

for h in hs:
    h.remove()
net.zero_grad()
```

- The order is last layer first, the reverse of the forward pass.
- A layer's `grad_input` is the previous layer's `grad_output` (same shapes above).
- The first layer has `grad_input` of `None`, because `x` does not require a gradient. PyTorch also prints a `UserWarning` about it.
- These hooks do not give you the gradients of the weights. Read `layer.weight.grad` after `backward()`, or use a tensor hook on the weight.

Return a tuple from the full backward hook to replace `grad_input`. Here the last layer sends zeros back, so the first layer gets no gradient at all:

```python
h = net[2].register_full_backward_hook(lambda module, grad_input, grad_output: (grad_input[0] * 0,))
net(x).sum().backward()

print(net[0].weight.grad.abs().sum())      # tensor(0.)
print(net[2].weight.grad.abs().sum() > 0)  # tensor(True)   its own weights still get one

h.remove()
net.zero_grad()
```

### Tensor hooks

These go on a tensor, not a module.

- `register_hook` runs every time a gradient for the tensor is computed. It gets that one gradient.
- `register_post_accumulate_grad_hook` runs after that gradient has been added into `.grad`. It gets the tensor itself, so `tensor.grad` is the running total.

Two backward calls show the difference:

```python
w = nn.Parameter(torch.tensor(1.0))
h1 = w.register_hook(lambda grad: print("register_hook:", grad))
h2 = w.register_post_accumulate_grad_hook(lambda p: print("post_accumulate:", p.grad))

(w * 2).backward()
# register_hook: tensor(2.)
# post_accumulate: tensor(2.)

(w * 3).backward()
# register_hook: tensor(3.)
# post_accumulate: tensor(5.)     2 + 3, gradients add up until you zero them

h1.remove()
h2.remove()
```

**Gradient of a middle value.** Only leaf tensors (parameters, inputs) keep a `.grad`. A value computed from them does not, but `register_hook` can catch it:

```python
a = torch.tensor(2.0, requires_grad=True)
b = a * 3   # not a leaf, b.grad stays None
c = b ** 2

grads = {}
h = b.register_hook(lambda g: grads.update(b=g))
c.backward()

print(grads["b"], a.grad)  # tensor(12.) tensor(36.)
h.remove()
```

**Changing a gradient.** Return a new tensor and it is used for the rest of the backward pass:

```python
a = torch.tensor(2.0, requires_grad=True)
b = a * 3
h = b.register_hook(lambda g: g * 0.5)
(b ** 2).backward()

print(a.grad)  # tensor(18.)   half of 36
h.remove()
```

### State dict hooks

Two run around saving (`state_dict()`), two around loading (`load_state_dict()`).

```python
def sd_pre(module, prefix, keep_vars):
    print("pre :", type(module).__name__, repr(prefix), keep_vars)


def sd_post(module, state_dict, prefix, local_metadata):
    print("post:", list(state_dict.keys()), repr(prefix), local_metadata)


h1 = net.register_state_dict_pre_hook(sd_pre)
h2 = net.register_state_dict_post_hook(sd_post)

torch.save(net.state_dict(), "net.pt")
# pre : Sequential '' False
# post: ['0.weight', '0.bias', '2.weight', '2.bias'] '' {'version': 1}

h1.remove()
h2.remove()
```

```python
def load_pre(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
    print("pre :", list(state_dict.keys()), repr(prefix), strict)


def load_post(module, incompatible_keys):
    print("post:", incompatible_keys)


h1 = net.register_load_state_dict_pre_hook(load_pre)
h2 = net.register_load_state_dict_post_hook(load_post)

net.load_state_dict(torch.load("net.pt"))
# pre : ['0.weight', '0.bias', '2.weight', '2.bias'] '' True
# post: <All keys matched successfully>

h1.remove()
h2.remove()
```

- `prefix` is the path of the module inside the model, like `"encoder."`. It is `''` for the top module.
- The post hook of `state_dict()` may edit the dict in place. The pre hook of `load_state_dict()` may edit the incoming dict in place.

**Loading an old checkpoint after a rename.** This is the practical use. Say the first layer used to be called `first` and old checkpoints still have that name:

```python
old = {k.replace("0.", "first."): v for k, v in torch.load("net.pt").items()}
print(list(old.keys()))
# ['first.weight', 'first.bias', '2.weight', '2.bias']


def rename(module, state_dict, prefix, *args):
    for key in list(state_dict.keys()):
        if key.startswith(prefix + "first."):
            state_dict[key.replace("first.", "0.", 1)] = state_dict.pop(key)


h = net.register_load_state_dict_pre_hook(rename)
print(net.load_state_dict(old))
# <All keys matched successfully>
h.remove()
```

### A hook on every module

`register_module_forward_hook` adds one forward hook to all modules in the program, without naming them:

```python
from torch.nn.modules.module import register_module_forward_hook

names = []
h = register_module_forward_hook(lambda module, args, output: names.append(type(module).__name__))
net(x)
h.remove()

print(names)  # ['Linear', 'ReLU', 'Linear', 'Sequential']
```

The same file has `register_module_forward_pre_hook`, `register_module_full_backward_hook` and `register_module_full_backward_pre_hook`. Use them for debugging only, and remove them right after.

---

## Gotcha: hooks that are never removed

A hook stays until its handle is removed. Registering it again adds a second copy, it does not replace the first. This happens easily in a notebook cell you run several times, or inside a loop:

```python
calls = []
for _ in range(3):
    net[0].register_forward_hook(lambda module, args, output: calls.append(1))

net(x)
print(len(calls))  # 3   one forward pass, three hook calls
```

The handles were thrown away, so there is nothing to call `remove()` on. The way out is to clear the module's hook dict:

```python
net[0]._forward_hooks.clear()
```

Keep every handle, or register with `with`.

---

## Gotcha: a hook that stores outputs keeps their graphs

The output a forward hook receives is still attached to the autograd graph. If you store it as it is, every stored tensor keeps its whole graph alive, and memory grows with each batch:

```python
kept = []
h = net[1].register_forward_hook(lambda module, args, output: kept.append(output))
net(x)
print(kept[0].grad_fn is not None)  # True    holds the graph
h.remove()

kept = []
h = net[1].register_forward_hook(lambda module, args, output: kept.append(output.detach()))
net(x)
print(kept[0].grad_fn is not None)  # False
h.remove()
```

Store `output.detach()`. Add `.cpu()` when the model is on a GPU and you collect many batches.

---

## More gotchas

- **Calling `layer.forward(x)` skips the hooks.** Hooks run inside `layer(x)`. Always call the module, not its `forward` method.
- **Full backward hooks and in-place layers.** A module with a full backward hook followed by an in-place operation such as `nn.ReLU(inplace=True)` raises `RuntimeError: Output 0 of BackwardHookFunction is a view and is being modified inplace`. Use `inplace=False` there.
- **Backward hooks only run when `backward()` runs.** Under `torch.no_grad()` forward hooks still run, backward hooks never do.
- **Do not change a gradient in place inside a hook.** Return a new tensor instead (`return grad * 0.5`, not `grad.mul_(0.5)`).
- **`register_post_accumulate_grad_hook` is for leaf tensors only.** On a computed value it raises `RuntimeError: post accumulate grad hooks cannot be registered on non-leaf tensors`. Use `register_hook` there.
- **`copy.deepcopy(model)` copies the hooks too.** Removing the handle on the original does not remove the hook from the copy.
- **Hooks are not saved.** They are not part of the `state_dict`. Register them again after you rebuild the model.
