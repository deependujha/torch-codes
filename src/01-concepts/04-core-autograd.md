# Core Autograd

How autograd keeps track of things: `requires_grad`, `grad_fn`, `is_leaf` and `.grad`, how the graph is linked together, and a few tricks that distributed training code builds on top of it.

This helper prints the four attributes of a tensor:

```python
import torch
from torch import nn


def print_tensor_info(tensor):
    print(
        f"tensor: {tensor}, requires_grad: {tensor.requires_grad}, "
        f"grad_fn: {tensor.grad_fn}, grad: {tensor.grad}, is_leaf: {tensor.is_leaf}"
    )


a = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(2.0)
c = a * b
c.backward()

print_tensor_info(a)
# tensor: 1.0, requires_grad: True, grad_fn: None, grad: 2.0, is_leaf: True
print_tensor_info(b)
# tensor: 2.0, requires_grad: False, grad_fn: None, grad: None, is_leaf: True
print_tensor_info(c)
# tensor: 2.0, requires_grad: True, grad_fn: <MulBackward0 object at 0x...>, grad: None, is_leaf: False
```

- A tensor with `requires_grad=True` has every operation on it tracked, and gets a gradient during backpropagation.
- To track them, autograd stores in `grad_fn` the function that created the tensor.
- A tensor created by you, not by an operation, is a **leaf** tensor: `is_leaf=True` and `grad_fn=None`. After `backward()` its gradient is stored in `.grad`.
- A tensor created by an operation is an **intermediate** tensor. It has a `grad_fn`, so gradients can flow through it, but its `.grad` stays `None` because gradients of intermediate tensors are not stored. (Reading `c.grad` above also prints a `UserWarning` saying exactly that.)

A tensor made from tensors that all have `requires_grad=False` has `requires_grad=False`, `grad_fn=None` and `is_leaf=True`:

```python
a = torch.tensor(1.0, requires_grad=False)
b = torch.tensor(2.0, requires_grad=False)

c = a * b

assert a.requires_grad == False and a.grad_fn is None and a.is_leaf == True
assert b.requires_grad == False and b.grad_fn is None and b.is_leaf == True
assert c.requires_grad == False and c.grad_fn is None and c.is_leaf == True
```

A tensor made from tensors where **any** has `requires_grad=True` has `requires_grad=True`, a `grad_fn` (the function used to create it) and `is_leaf=False`:

```python
a = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(2.0, requires_grad=False)

c = a * b

assert a.requires_grad == True and a.grad_fn is None and a.is_leaf == True
assert b.requires_grad == False and b.grad_fn is None and b.is_leaf == True
assert c.requires_grad == True and c.grad_fn is not None and c.is_leaf == False
```

| Tensor | `requires_grad` | `grad_fn` | `is_leaf` | `.grad` after `backward()` |
|---|---|---|---|---|
| created by you, `requires_grad=True` | `True` | `None` | `True` | filled |
| created by you, `requires_grad=False` | `False` | `None` | `True` | `None` |
| result of an operation, some input requires grad | `True` | set | `False` | `None` (unless `retain_grad()`) |
| result of an operation, no input requires grad | `False` | `None` | `True` | `None` |

---

## `grad_fn`

<img src="images/autograd_graph_mul_backward.png" alt="Autograd graph for c = a * b: leaf tensors a and b feed a Mul operation that produces c, whose grad_fn MulBackward points to AccumulateGrad for a and None for b" style="background: #fff; padding: 8px; border-radius: 6px;">


- `grad_fn` is an attribute of a tensor that points to the function that created it. Autograd uses it to track operations and to compute gradients during backpropagation. A tensor created by you has `grad_fn=None`. A tensor created by an operation on tensors with `requires_grad=True` has a `grad_fn`.

- `grad_fn.next_functions` is a tuple with the next functions in the graph. Each element is a pair `(function, index)`, one pair per input of the operation. This is how autograd walks the graph backward.

```python
a = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(2.0, requires_grad=False)

ops = {
    "a + b": a + b,
    "a * b": a * b,
    "a / b": a / b,
    "a - b": a - b,
    "a ** b": a ** b,
    "sin(a)": torch.sin(a),
    "cos(a)": torch.cos(a),
    "exp(a)": torch.exp(a),
    "log(a)": torch.log(a),
}

for name, t in ops.items():
    print(f"{name:7} {type(t.grad_fn).__name__}: {t.grad_fn.next_functions}")
# a + b   AddBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0), (None, 0))
# a * b   MulBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0), (None, 0))
# a / b   DivBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0), (None, 0))
# a - b   SubBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0), (None, 0))
# a ** b  PowBackward1: ((<AccumulateGrad object at 0x7de76d75de70>, 0), (None, 0))
# sin(a)  SinBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0),)
# cos(a)  CosBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0),)
# exp(a)  ExpBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0),)
# log(a)  LogBackward0: ((<AccumulateGrad object at 0x7de76d75de70>, 0),)
```

- Backward first runs `grad_fn` to get the gradient for the current function, then moves on to its `next_functions` (previous in the forward graph, next in the backward graph).

- A tensor that does not require a gradient shows up in `next_functions` as `None`, because there is nothing to compute for it. That is `b` above.

- A leaf tensor that requires a gradient shows up as an `AccumulateGrad` object. That node is what adds the incoming gradient into the tensor's `.grad`. It is the same object in every line above, because every operation used the same `a`.

Following `next_functions` from the output walks the whole graph:

```python
x = torch.tensor(1.0, requires_grad=True)
y = torch.sin(x) * 2 + 1


def walk(fn, depth=0):
    if fn is None:
        return
    print("  " * depth + type(fn).__name__)
    for nxt, _ in fn.next_functions:
        walk(nxt, depth + 1)


walk(y.grad_fn)
# AddBackward0
#   MulBackward0
#     SinBackward0
#       AccumulateGrad
```

- We can also apply hooks to the `grad_fn` of a tensor. The hook gets two tuples: `grad_inputs` (what this node sends on, the gradients w.r.t. the operation's inputs) and `grad_outputs` (what this node received, the gradients w.r.t. its output).

```python
a = torch.tensor(1.0, requires_grad=True)
b = torch.sin(a)
c = b * 2


def hook_fn(grad_inputs, grad_outputs):
    print("grad_inputs:", grad_inputs)
    print("grad_outputs:", grad_outputs)


handle = b.grad_fn.register_hook(hook_fn)
c.backward()
# grad_inputs: (tensor(1.0806),)     2 * cos(1), sent on to a
# grad_outputs: (tensor(2.),)        dc/db, received from MulBackward0
handle.remove()
```

---

## what is `index` in `next_functions`?

One function can produce several outputs. The `index` in a `(function, index)` pair says **which output of that function** was used as the input here. For functions with one output it is always `0`, which is why every pair above ends in `0`.

`.unbind()` splits a tensor into its elements, so it is one function with several outputs, and the index becomes visible:

```python
a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
b, c, d = a.unbind()

print(b, c, d)
# tensor(1., grad_fn=<UnbindBackward0>) tensor(2., grad_fn=<UnbindBackward0>) tensor(3., grad_fn=<UnbindBackward0>)

m = b * c
n = m * d

print(m.grad_fn.next_functions)
# ((<UnbindBackward0 object at 0x7de76d9d9780>, 0), (<UnbindBackward0 object at 0x7de76d9d9780>, 1))
print(n.grad_fn.next_functions)
# ((<MulBackward0 object at 0x7de76dfc8a30>, 0), (<UnbindBackward0 object at 0x7de76d9d9780>, 2))
```

- `m = b * c` uses output `0` and output `1` of the same `UnbindBackward0` node.
- `n = m * d` uses output `0` of the `MulBackward0` that made `m`, and output `2` of the unbind node.

Autograd needs the index to send each gradient back to the right output slot.

---

## Distributed training techniques and autograd

Many distributed training techniques use autograd in clever ways to build parallel solutions.

- During `backward()`, `.grad` is not filled for intermediate tensors. Their `grad_fn.next_functions` carry the gradient on until the leaf tensors, and only leaf tensors get a `.grad`.

- If you do want `.grad` on an intermediate tensor, call `retain_grad()` on it before `backward()`.

```python
a = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(2.0, requires_grad=True)

c = a * b
c.retain_grad()  # keep the gradient of the intermediate tensor
d = c * 2

d.backward()
print(a.grad, b.grad, c.grad)  # tensor(4.) tensor(2.) tensor(2.)
```

- Distributed code wants to run something **right after the gradient of a parameter has been stored**: add it into a `main gradient`, queue a callback that waits for gradient synchronization, mark the parameter as ready to sync, and so on.

- A leaf tensor has no `grad_fn`, so there is no node on it to hook. The node we want is its `AccumulateGrad`, and that is only reachable through the `next_functions` of some tensor made from the leaf.

- The trick: make a dummy tensor from the leaf, just to get a `grad_fn`. Its `next_functions[0][0]` is the leaf's `AccumulateGrad` node. Hook that.

```python
a = torch.tensor(1.0, requires_grad=True)
print(a.grad_fn)  # None

dummy = a.expand_as(a)  # a dummy tensor that has a grad_fn
print(dummy.grad_fn, dummy.grad_fn.next_functions)
# <ExpandBackward0 object at 0x...> ((<AccumulateGrad object at 0x...>, 0),)


def hook_fn(*args):
    print("hook args:", args, "| a.grad:", a.grad)


grad_acc_fn = dummy.grad_fn.next_functions[0][0]
grad_acc_fn.register_hook(hook_fn)

b = dummy * 2
b.backward()
# hook args: ((), (tensor(2.),)) | a.grad: tensor(2.)

a.grad = None
(a * 5).backward()  # dummy is not used here at all
# hook args: ((), (tensor(5.),)) | a.grad: tensor(5.)
```

- The hook runs **after** the gradient is stored: `a.grad` is already set inside it.
- The `AccumulateGrad` node belongs to `a`, not to `dummy`. Once hooked, it fires for every backward pass that reaches `a`, as the second call shows.
- Keep a reference to `grad_acc_fn` (the code below stores them in a list) so the node and its hook stay alive.

> [!NOTE]
> Newer PyTorch has a public API for the same moment: `tensor.register_post_accumulate_grad_hook(fn)`, covered in [Hooks](./03-hooks.md#register_post_accumulate_grad_hook). The `expand_as` trick is still what you will read in Megatron-LM and picotron.
>
> ```python
> a = torch.tensor(1.0, requires_grad=True)
> a.register_post_accumulate_grad_hook(lambda p: print("post accumulate | a.grad:", p.grad))
> (a * 2).backward()
> # post accumulate | a.grad: tensor(2.)
> ```

---

## `.grad` vs `.main_grad`

For gradient accumulation and proper synchronization in distributed training, the accumulated gradient of a parameter is kept in `.main_grad` instead of `.grad`. This gives the training code full control over accumulation and makes sure gradients are synchronized across processes.

- `.main_grad` holds the accumulated gradient before synchronization.
- After synchronization is done, `.grad` is set to the synchronized value so a normal optimizer can use it.

`main_grad` is not a PyTorch attribute. It is just a name these codebases attach to each parameter. The mechanism in a few lines:

```python
torch.manual_seed(0)
model = nn.Linear(2, 1)
grad_accs = []


def make_hook(param):
    def param_hook(*unused):
        param.main_grad.add_(param.grad)  # accumulate into main_grad
        param.grad = None                 # and clear .grad
    return param_hook


for param in model.parameters():
    param.main_grad = torch.zeros_like(param)
    grad_acc_fn = param.expand_as(param).grad_fn.next_functions[0][0]
    grad_acc_fn.register_hook(make_hook(param))
    grad_accs.append(grad_acc_fn)  # keep them alive

x = torch.ones(1, 2)
for _ in range(3):  # three micro batches
    model(x).sum().backward()

print(model.weight.grad, model.weight.main_grad)
# None tensor([[3., 3.]])

# (gradient synchronization across processes would happen here)
for p in model.parameters():
    p.grad = p.main_grad.to(p.dtype)
print(model.weight.grad)
# tensor([[3., 3.]])
```

The real thing, from picotron's data parallel wrapper:

```python
# code from: https://github.com/huggingface/picotron/blob/0035cce0e04afd6192763b11efe50010d8ad0f71/picotron/data_parallel/data_parallel.py
    def register_backward_hook(self):
        """
        Registers a backward hook to manually accumulate and synchronize gradients.
        
        This hook serves two main purposes:
        1. PyTorch does not natively support gradient accumulation with mixed precision.
        2. After gradient accumulation, it flags parameters as ready for synchronization.
        
        The gradient accumulation functions are stored to prevent them from going out of scope.
        
        References:
        - https://github.com/NVIDIA/Megatron-LM/issues/690
        - https://pytorch.org/docs/stable/generated/torch.autograd.graph.Node.register_hook.html
        - https://arxiv.org/abs/2006.15704 (page 5)
        """
        self.grad_accs = []
        for param in self.module.parameters():
            if param.requires_grad:
                # Expand so we get access to grad_fn.
                param_tmp = param.expand_as(param)
                # Get the gradient accumulator function.
                grad_acc_fn = param_tmp.grad_fn.next_functions[0][0]
                grad_acc_fn.register_hook(self._make_param_hook(param, self.bucket_manager))
                self.grad_accs.append(grad_acc_fn)
                
    def _make_param_hook(self, param: torch.nn.Parameter,bucket_manager: BucketManager):
        """
        Creates the a hook for each parameter to handle gradient accumulation and synchronization.
        """
        def param_hook(*unused):
            """
            The hook called after the gradient is ready. It performs the following:
            1. Accumulates the gradient into the main gradient.
            2. Adds a post-backward callback to wait for gradient synchronization completion.
            3. Marks the parameter as ready for synchronization.
            """
            if param.requires_grad:
                assert param.grad is not None
                param.main_grad.add_(param.grad.data) # accumulate the gradients
                param.grad = None
                
                # skip the gradient synchronization (gradient accumulation/PP micro batches)
                if self.require_backward_grad_sync:
                    # Add a callback to wait for gradient synchronization. Ensures the callback is added only once.
                    # Callback is executed after the backward pass. It should be added per backward pass.
                    if not self._post_backward_callback_set:
                        Variable._execution_engine.queue_callback(self._post_backward)
                        self._post_backward_callback_set = True
                        
                    # mark the parameter as ready for gradient synchronization. 
                    bucket_manager.mark_param_as_ready(param) 
        return param_hook
    
    @contextlib.contextmanager
    def no_sync(self):
        """A context manager to disable gradient synchronization."""
        self.require_backward_grad_sync = False
        yield
        self.require_backward_grad_sync = True
        
    def _post_backward(self):
        """
        A post-backward callback that waits for gradient synchronization to finish, then copies 
        the synchronized gradients back to the parameters' grad attribute.
        
        This method is called after the backward pass and before the optimizer step.
        """
        self.bucket_manager.wait()
        self._post_backward_callback_set = False
        # copy to params.grad so we can use the optimizer to update the parameters
        for p in self.module.parameters():
            if p.requires_grad:
                p.grad = p.main_grad.to(p.dtype) # In PyTorch, you cannot assign a gradient with one data type to a tensor of another data type.
```

This is an excerpt from a class, so it does not run on its own. `Variable._execution_engine.queue_callback` is explained [below](#adding-callback).

---

## `tensor.data` vs `tensor.detach()`

Both give a new tensor that shares the same storage as the original and does not require gradients.

- `tensor.data` is the old way. It can lead to wrong results without any error, and is not recommended.
- `tensor.detach()` is the recommended way.

```python
a = torch.tensor(1.0, requires_grad=True)
b = a.data      # old, not recommended
c = a.detach()  # recommended
```

`detach()` is safer because it stops the gradient history but keeps autograd's safety tracking alive. `tensor._version` is a counter of the in-place operations done on a tensor. A detached tensor **shares** this counter with the original, so if you change the detached tensor in place, autograd notices that a value it needs for backward has changed, and raises an error:

```python
a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
out = a.sigmoid()  # sigmoid's backward needs the values of `out`

c = out.detach()
c.zero_()                  # also zeroes `out`, same storage
print(out, out._version)   # tensor([0., 0., 0.], grad_fn=<SigmoidBackward0>) 1

try:
    out.sum().backward()
except RuntimeError as e:
    print(e)
# one of the variables needed for gradient computation has been modified by an inplace operation:
# [torch.FloatTensor [3]], which is output 0 of Sigmoid, is at version 1; expected version 0 instead. ...
```

`tensor.data` bypasses autograd metadata, version tracking and safety checks. The same in-place change goes unnoticed, and `backward()` returns a **wrong gradient without any error**:

```python
a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
out = a.sigmoid()

c = out.data
c.zero_()
print(out._version)  # 0   the change was not counted

out.sum().backward()
print(a.grad)        # tensor([0., 0., 0.])   wrong

# the correct gradient, with nothing modified:
a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
a.sigmoid().sum().backward()
print(a.grad)        # tensor([0.1966, 0.1050, 0.0452])
```

---

## `torch.autograd's Variable`

`torch.autograd.Variable` is a leftover name from old PyTorch, when tensors had to be wrapped in a `Variable` to get gradients. Today it is the same thing as a tensor. What makes it useful in advanced code is `Variable._execution_engine`: a direct handle to the C++ autograd engine, for when you want more control over the autograd mechanics.

Both methods below start with an underscore path. They are private and can change between versions.

### adding callback

- `Variable._execution_engine.queue_callback(fn)` adds a callback that runs once the current backward pass is done.
- This is for work that has to happen after backward, such as waiting for gradient synchronization in distributed training.

```python
from torch.autograd import Variable

torch.manual_seed(0)
model = nn.Linear(1, 2)
opt = torch.optim.Adam(model.parameters(), lr=0.1)


def blitz():
    print("callback: backward is finished")


def hook_fn(grad):
    Variable._execution_engine.queue_callback(blitz)
    print(f"hook: {grad=}")
    return grad


out = model(torch.tensor([3.0]))
out.register_hook(hook_fn)

out.sum().backward()
print("going for opt.step()")
opt.step()
print("all done")
# hook: grad=tensor([1., 1.])
# callback: backward is finished
# going for opt.step()
# all done
```

The callback is queued from inside a hook, in the middle of backward. It runs when backward ends, before `backward()` returns. It is queued for that one backward pass only, so it has to be added again on the next one.

### Directly call `C++` autograd engine

- `tensor.backward()` checks in Python that the output tensor and the gradient you pass have the same shape. The C++ engine's `run_backward` skips that Python check. It only compares the gradient with the shape the **graph** recorded.
- This is the trick used in Megatron-LM's pipeline parallelism. Once a stage has sent its output tensor to the next stage, the values are no longer needed, only the `.grad_fn`. So the values are thrown away to save memory, which changes the tensor's shape, and `tensor.backward()` would now fail the shape check. Calling the C++ engine directly still works.

```python
w = torch.tensor([1.0, 2.0], requires_grad=True)
output = w * 3

output.data = torch.empty(1)  # free the values, keep the graph
print(output.shape, output.grad_fn)
# torch.Size([1]) <MulBackward0 object at 0x...>

grad_output = torch.ones(2)  # the gradient that comes back from the next stage

try:
    output.backward(gradient=grad_output)
except RuntimeError as e:
    print(e)
# Mismatch in shape: grad_output[0] has a shape of torch.Size([2]) and output[0] has a shape of torch.Size([1]).

# Call c++ engine [ see torch/csrc/autograd/python_engine.cpp ]
Variable._execution_engine.run_backward(
    tensors=(output,),
    grad_tensors=(grad_output,),
    keep_graph=False,
    create_graph=False,
    inputs=tuple(),
    allow_unreachable=True,
    accumulate_grad=True,
)
print(w.grad)  # tensor([3., 3.])
```

The `run_backward` call is taken from [Megatron-LM's schedules.py](https://github.com/NVIDIA/Megatron-LM/blob/e33c8f78a35765d5aa37475a144da60e8a2349d1/megatron/core/pipeline_parallel/schedules.py#L121).

---

## Gotchas

- **Reading `.grad` of an intermediate tensor.** It is `None` and PyTorch prints a `UserWarning`. Call `retain_grad()` on the tensor before `backward()`, or use a [tensor hook](./03-hooks.md#register_hook).
- **`is_leaf=True` does not mean it gets a gradient.** A tensor with `requires_grad=False` is also a leaf. Only leaves with `requires_grad=True` get a `.grad`.
- **Changing `tensor.data` in place.** Autograd does not see it, and gradients can come out wrong with no error. Use `detach()`, or do the update under `torch.no_grad()`.
- **A detached tensor still shares memory.** `detach()` does not copy. Changing it in place changes the original too. Use `detach().clone()` when you need your own copy.
- **Losing the `AccumulateGrad` reference.** In the `expand_as` trick, store `grad_acc_fn` somewhere (a list on the object), as picotron does.
- **`Variable._execution_engine` is private.** `queue_callback` and `run_backward` have no stability promise. Their arguments were checked here on torch 2.15.
