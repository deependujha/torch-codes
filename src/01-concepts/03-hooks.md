# Hooks, Backward Pass & retain_graph

Hooks let you run your own function inside the forward or backward pass. To use the backward ones you first need a clear picture of what the backward pass does, so this page starts there.

## Backward Pass

### Forward vs backward computation

The forward pass is just value construction:

\\[ y_1 = f(x, W_1) \\]

\\[ y_2 = f(y_1, W_2) \\]

\\[ y_3 = f(y_2, W_3) \\]

\\[ L = \text{LossFn}(y_3, t) \\]

Nothing "learns" here. We are just building a computation graph.

The backward pass is **graph traversal in reverse**, applying the chain rule locally at each node.

Calling:

```python
loss.backward()
```

starts it with:

\\[ \frac{\partial L}{\partial L} = 1 \\]

This is not deep, just the seed. From here, every node asks:

> "Given the gradient of my output, how do I produce gradients of my inputs and parameters?"

---

### Step-by-step backward flow

**1. Loss node**

\\[ \frac{\partial L}{\partial y_3} \quad \text{(defined by the loss function)} \\]

**2. Layer 3**

Given \\( y_3 = f(y_2, W_3) \\):

\\[ \text{gradient w.r.t. weights} = \frac{\partial L}{\partial W_3} = \frac{\partial L}{\partial y_3} \cdot \frac{\partial y_3}{\partial W_3} \\]

\\[ \text{gradient w.r.t. input} = \frac{\partial L}{\partial y_2} = \frac{\partial L}{\partial y_3} \cdot \frac{\partial y_3}{\partial y_2} \\]

Two outputs. Always two. One gradient is for updating the parameters, the other is for passing the learning signal back to earlier layers.

**3. Layer 2**

Same pattern:

\\[ \text{gradient w.r.t. weights} = \frac{\partial L}{\partial W_2} = \frac{\partial L}{\partial y_2} \cdot \frac{\partial y_2}{\partial W_2} \\]

\\[ \text{gradient w.r.t. input} = \frac{\partial L}{\partial y_1} = \frac{\partial L}{\partial y_2} \cdot \frac{\partial y_2}{\partial y_1} \\]

And so on until the input. This is the whole backward pass.

---

### Why we compute **both** gradients

Every layer consumes a gradient and produces **two kinds of gradients**:

```text
incoming gradient
        ↓
┌─────────────────┐
│     Layer       │
└─────────────────┘
   ↓           ↓
parameter grad   input grad
```

- **Parameter gradients** are used by the optimizer to update the model's weights.
- **Input gradients** carry the learning signal backward so earlier layers can compute their own gradients.

If we only computed parameter gradients, the signal would stop at that layer. Earlier layers would receive nothing, and learning would silently fail. Backward is not just about updating weights. It is about **moving information backward through the graph**.

---

### Where the dependency shows up (explicitly)

Let:

\\[ h = \text{Layer}_1(x), \quad y = \text{Layer}_2(h), \quad L = \text{Loss}(y) \\]

Then the gradient of the loss w.r.t. Layer 1's parameters is:

\\[ \frac{\partial L}{\partial W_1} = \underbrace{\frac{\partial L}{\partial h}}_{\text{from Layer 2}} \cdot \frac{\partial h}{\partial W_1} \\]

And that first term:

\\[ \frac{\partial L}{\partial h} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial h} \\]

is **exactly the input gradient computed by Layer 2**.

> No input gradient → chain rule breaks → learning stops.

So each gradient is a product of two things:

- the **upstream gradient**, which comes from the next layer;
- the **local derivative**, which comes from this layer's own forward math.

> [!NOTE]
> \\( \frac{\partial h}{\partial W_1} \\) comes from Layer 1's own forward definition \\( h = f(x, W_1) \\). It is a local derivative and does not depend on the loss or on Layer 2.

The same thing in code, with one number per layer so it can be checked by hand:

```python
import torch

x = torch.tensor(2.0)
w1 = torch.tensor(3.0, requires_grad=True)
w2 = torch.tensor(4.0, requires_grad=True)

h = w1 * x   # layer 1 -> 6
y = w2 * h   # layer 2 -> 24
L = y ** 2   # loss    -> 576

h.retain_grad()  # keep the gradient of middle values so we can print them
y.retain_grad()
L.backward()

print(y.grad)   # tensor(48.)    dL/dy  = 2 * y
print(w2.grad)  # tensor(288.)   dL/dw2 = dL/dy * h      (parameter grad of layer 2)
print(h.grad)   # tensor(192.)   dL/dh  = dL/dy * w2     (input grad of layer 2)
print(w1.grad)  # tensor(384.)   dL/dw1 = dL/dh * x      (needs the line above)
```

---

## `retain_graph=True`

During the forward pass, PyTorch builds a computation graph that records every operation on tensors with `requires_grad=True`. The backward pass walks this graph to compute gradients.

By default, **calling `backward()` frees the graph** to save memory. Once freed, the same graph cannot be used again.

```python
x = torch.tensor(1.0, requires_grad=True)
y = x ** 2

y.backward()  # computes dy/dx and frees the graph

try:
    y.backward()
except RuntimeError as e:
    print(e)
# Trying to backward through the graph a second time (or directly access saved tensors after they
# have already been freed). Saved intermediate values of the graph are freed when you call
# .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the
# graph a second time or if you need to access saved tensors after calling backward.
```

This is intentional: most training loops need **one backward pass per forward pass**.

---

### What `retain_graph=True` changes

It tells autograd **not to free the graph** after the backward pass, so you can call `backward()` again on the **same forward graph**, at the cost of more memory.

```python
x = torch.tensor(1.0, requires_grad=True)
y = x ** 2

y.backward(retain_graph=True)
print(x.grad)  # tensor(2.)

y.backward()
print(x.grad)  # tensor(4.)   gradients accumulate
```

Gradients **accumulate** by default. The second backward adds to the first.

> [!WARNING]
> Leave `retain_graph` off on the last backward call, so the graph is freed once all backward passes are done.

---

### When `retain_graph=True` is actually needed

Only when **several backward passes depend on the same forward computation**.

**1. Multiple losses from the same graph**

For example adversarial setups, where several losses share part of the forward graph.

```python
from torch import nn

torch.manual_seed(0)
model = nn.Linear(3, 1)
inp = torch.randn(4, 3)

out = model(inp)
loss1 = out.pow(2).mean()
loss2 = out.abs().mean()

loss1.backward(retain_graph=True)  # the graph must survive for loss2
loss2.backward()                   # last one: let the graph go
```

Both losses depend on the same `out`, so the graph must survive the first backward.

> [!TIP]
> If you just want the sum of the gradients, add the losses and call backward once. It gives the same result and needs no `retain_graph`:
>
> ```python
> grad_two_calls = model.weight.grad.clone()
> model.zero_grad()
>
> out = model(inp)
> (out.pow(2).mean() + out.abs().mean()).backward()
> print(torch.allclose(grad_two_calls, model.weight.grad))  # True
> ```

**2. Higher-order gradients**

A gradient of a gradient. `create_graph=True` records the backward pass itself as a new graph, so you can call backward on the result. It also keeps the original graph.

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3

(g,) = torch.autograd.grad(y, x, create_graph=True)
print(g)       # tensor(12., grad_fn=<MulBackward0>)   dy/dx   = 3 * x^2

g.backward()
print(x.grad)  # tensor(12.)                           d2y/dx2 = 6 * x
```

---

## Hooks in PyTorch tensors and modules

Hooks let you **inject custom behaviour** at fixed points of the forward or backward pass without changing the code of the model or the loss.

- When you attach a hook to a tensor or a module, PyTorch calls it automatically at the right time.
- Attaching a hook returns a `handle`. Call `handle.remove()` to stop the hook and free it.
- **Hooks observe or modify values when the graph is run, not when it is built.**

All of them at a glance. "Can return" is what a hook may return to replace a value. Returning nothing changes nothing.

| On | Method | Runs | Hook arguments | Can return |
|---|---|---|---|---|
| Tensor | `register_hook` | each time a gradient for the tensor is computed | `grad` | new `grad` |
| Tensor | `register_post_accumulate_grad_hook` | after the gradient is added into `.grad` | `tensor` | |
| Module | `register_forward_pre_hook` | before `forward` | `module, args` | new `args` |
| Module | `register_forward_hook` | after `forward` | `module, args, output` | new `output` |
| Module | `register_full_backward_pre_hook` | backward, before the module's gradients are computed | `module, grad_output` | new `grad_output` |
| Module | `register_full_backward_hook` | backward, after the module's gradients are computed | `module, grad_input, grad_output` | new `grad_input` |
| Module | `register_state_dict_pre_hook` | before `state_dict()` | `module, prefix, keep_vars` | |
| Module | `register_state_dict_post_hook` | after `state_dict()` | `module, state_dict, prefix, local_metadata` | |
| Module | `register_load_state_dict_pre_hook` | before `load_state_dict()` | `module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs` | |
| Module | `register_load_state_dict_post_hook` | after `load_state_dict()` | `module, incompatible_keys` | |

### Get all register hooks

```python
import torch
from torch import nn


def is_register_hook(name: str):
    return name.startswith("register") and name.endswith("hook")


def get_all_register_hooks(obj: object):
    return [fn for fn in dir(obj) if is_register_hook(fn)]


print(get_all_register_hooks(torch.tensor(1.0, requires_grad=True)))
# ['register_hook', 'register_post_accumulate_grad_hook']

print(get_all_register_hooks(nn.Linear(2, 2)))
# ['register_backward_hook', 'register_forward_hook', 'register_forward_pre_hook',
#  'register_full_backward_hook', 'register_full_backward_pre_hook',
#  'register_load_state_dict_post_hook', 'register_load_state_dict_pre_hook',
#  'register_state_dict_post_hook', 'register_state_dict_pre_hook']
```

`register_backward_hook` is the old, deprecated version of `register_full_backward_hook`. Do not use it.

---

### Tensor Hooks 🪝

#### `register_hook`

Called every time a gradient is computed for the tensor during a backward pass. It gets the gradient of **that one backward pass**, before it is added into `.grad`.

#### `register_post_accumulate_grad_hook`

Called **after** that gradient has been added into `.grad`. It gets the tensor itself, so `tensor.grad` is the accumulated total.

```python
w = nn.Parameter(torch.tensor(1.0))


def hook1(grad):
    print("register_hook:", grad)


def hook2(p):
    print("post_accumulate:", p.grad)


handle_1 = w.register_hook(hook1)
handle_2 = w.register_post_accumulate_grad_hook(hook2)

y1 = w * 2  # w gets a gradient of 2
y1.backward()
# register_hook: tensor(2.)
# post_accumulate: tensor(2.)

y2 = w * 3  # w gets another 3, total 5
y2.backward()
# register_hook: tensor(3.)
# post_accumulate: tensor(5.)

handle_1.remove()
handle_2.remove()
```

- Both hooks run on each backward pass. `register_hook` sees that pass's own gradient, `register_post_accumulate_grad_hook` sees the running total.
- `y1` and `y2` are two separate graphs, so no `retain_graph=True` is needed here.
- Use `register_post_accumulate_grad_hook` when you want the final value in `.grad`. Use `register_hook` to see or change each gradient before it is accumulated.

**Changing a gradient.** Return a new tensor from `register_hook` and it is used for the rest of the backward pass:

```python
a = torch.tensor(2.0, requires_grad=True)
b = a * 3
h = b.register_hook(lambda g: g * 0.5)
(b ** 2).backward()

print(a.grad)  # tensor(18.)   half of 36
h.remove()
```

`b` is a middle value (not a leaf), so it has no `.grad`. A `register_hook` on it is also the way to read its gradient without `retain_grad()`.

---

### Module Hooks 🪝

#### `register_forward_pre_hook`

Called **before** the module's `forward`. You can inspect the input, or return a new tuple to replace it.

```python
torch.manual_seed(0)
my_module = nn.Linear(2, 2)
input_tensor = torch.tensor([[1.0, 2.0]])


def hook_fn(module, args):
    print("module:", type(module).__name__)
    print("input:", args)


handle = my_module.register_forward_pre_hook(hook_fn)
output = my_module(input_tensor)
# module: Linear
# input: (tensor([[1., 2.]]),)
handle.remove()  # remove the hook when done
```

The input is always a tuple, because a module can take several positional arguments.

#### `register_forward_hook`

Called **after** `forward`. You can inspect the output, or return a new value to replace it.

```python
def hook_fn(module, args, output):
    print("module:", type(module).__name__)
    print("input:", args)
    print("output:", output)


handle = my_module.register_forward_hook(hook_fn)
output = my_module(input_tensor)
# module: Linear
# input: (tensor([[1., 2.]]),)
# output: tensor([[ 0.4810, -1.4331]], grad_fn=<AddmmBackward0>)
handle.remove()
```

The most common use is grabbing the output of a middle layer:

```python
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
features = {}

handle = net[1].register_forward_hook(lambda module, args, output: features.update(relu=output.detach()))
net(torch.randn(3, 4))
handle.remove()

print(features["relu"].shape)  # torch.Size([3, 8])
```

By default the hook only sees positional inputs. Register with `with_kwargs=True` and it is called as `hook(module, args, kwargs, output)`.

#### `register_full_backward_hook`

Called during the backward pass, **after** the gradients for the module have been computed. In the words of the [backward pass](#why-we-compute-both-gradients) section:

- `grad_output` is the incoming gradient: the loss w.r.t. the module's **output**.
- `grad_input` is the input gradient: the loss w.r.t. the module's **input**. This is what goes to the layer before.

```python
input_tensor = torch.tensor([[1.0, 2.0]], requires_grad=True)


def hook_fn(module, grad_input, grad_output):
    print("module:", type(module).__name__)
    print("grad_input:", grad_input)
    print("grad_output:", grad_output)


handle = my_module.register_full_backward_hook(hook_fn)
output = my_module(input_tensor)
output.sum().backward()
# module: Linear
# grad_input: (tensor([[-0.5873, -0.1411]]),)
# grad_output: (tensor([[1., 1.]]),)
handle.remove()
```

- Return a tuple to replace `grad_input`.
- It does **not** give you the parameter gradients. Read `my_module.weight.grad` after `backward()`, or put a tensor hook on the weight.
- If the input does not require a gradient (the first layer of a model), `grad_input` is `(None,)`.

#### `register_full_backward_pre_hook`

Called during the backward pass, **before** the module's gradients are computed. It only gets `grad_output`, and can return a new one for the module to use.

```python
def hook_fn(module, grad_output):
    print("module:", type(module).__name__)
    print("grad_output:", grad_output)


handle = my_module.register_full_backward_pre_hook(hook_fn)
output = my_module(input_tensor)
output.sum().backward()
# module: Linear
# grad_output: (tensor([[1., 1.]]),)
handle.remove()
```

With both hooks on one module, the pre hook runs first and the full hook sees what it returned:

```python
h1 = my_module.register_full_backward_pre_hook(lambda module, grad_output: (grad_output[0] * 10,))
h2 = my_module.register_full_backward_hook(lambda module, grad_input, grad_output: print(grad_output))

my_module(input_tensor).sum().backward()
# (tensor([[10., 10.]]),)

h1.remove()
h2.remove()
```

---

### State dict hooks

`register_state_dict_pre_hook` and `register_state_dict_post_hook` run before and after `state_dict()` builds the dict, which is what happens when you save.

```python
torch.manual_seed(0)
my_module = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))


# runs before the state_dict is built, so there is no dict yet
def pre_hook_fn(module, prefix, keep_vars):
    print("pre  | module:", type(module).__name__, "| prefix:", repr(prefix), "| keep_vars:", keep_vars)


# can modify the state_dict in place
def post_hook_fn(module, state_dict, prefix, local_metadata):
    print("post | keys:", list(state_dict.keys()), "| prefix:", repr(prefix), "| local_metadata:", local_metadata)


pre_handle = my_module.register_state_dict_pre_hook(pre_hook_fn)
post_handle = my_module.register_state_dict_post_hook(post_hook_fn)

torch.save(my_module.state_dict(), "model_state.pth")
# pre  | module: Sequential | prefix: '' | keep_vars: False
# post | keys: ['0.weight', '0.bias', '2.weight', '2.bias'] | prefix: '' | local_metadata: {'version': 1}

pre_handle.remove()
post_handle.remove()
```

`prefix` is the path of the module inside the model, like `"encoder."`. It is `''` for the top module.

### Loading state dict hooks

`register_load_state_dict_pre_hook` and `register_load_state_dict_post_hook` run before and after `load_state_dict()`.

```python
def pre_hook_fn(module, state_dict, *args):
    # full signature:
    # hook(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
    print("pre  | keys:", list(state_dict.keys()))
    print("pre  | args:", args)


def post_hook_fn(module, incompatible_keys):
    print("post | incompatible keys:", incompatible_keys)


pre_handle = my_module.register_load_state_dict_pre_hook(pre_hook_fn)
post_handle = my_module.register_load_state_dict_post_hook(post_hook_fn)

my_module.load_state_dict(torch.load("model_state.pth"))
# pre  | keys: ['0.weight', '0.bias', '2.weight', '2.bias']
# pre  | args: ('', {'version': 1}, True, [], [], [])
# post | incompatible keys: <All keys matched successfully>

pre_handle.remove()
post_handle.remove()
```

The pre hook can edit the incoming dict in place. That makes it the place to fix old checkpoints, for example after a layer was renamed:

```python
old = {k.replace("0.", "first."): v for k, v in torch.load("model_state.pth").items()}
print(list(old.keys()))
# ['first.weight', 'first.bias', '2.weight', '2.bias']


def rename(module, state_dict, prefix, *args):
    for key in list(state_dict.keys()):
        if key.startswith(prefix + "first."):
            state_dict[key.replace("first.", "0.", 1)] = state_dict.pop(key)


handle = my_module.register_load_state_dict_pre_hook(rename)
print(my_module.load_state_dict(old))
# <All keys matched successfully>
handle.remove()
```

---

## Gotcha: hooks that are never removed

A hook stays until its handle is removed. Registering it again adds a second copy, it does not replace the first. This happens easily in a notebook cell you run several times, or inside a loop:

```python
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
x = torch.randn(3, 4)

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

Keep every handle. Or register with `with`, which removes the hook at the end of the block:

```python
with net[0].register_forward_hook(lambda module, args, output: print("hi")):
    net(x)  # hi
net(x)      # prints nothing
```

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
- **`retain_graph=True` on every backward call.** It hides the "backward through the graph a second time" error but keeps every graph in memory. If you hit that error in a normal training loop, the real cause is usually a tensor from an earlier step being reused (a hidden state, a running loss). Detach that tensor instead.
