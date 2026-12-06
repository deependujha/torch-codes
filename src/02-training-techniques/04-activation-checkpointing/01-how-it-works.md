# How It Works

Do not keep the activations of a block for the backward pass. Keep only the block's **input**, and run the block's forward a second time during backward to get the activations back. Memory goes down a lot, each step gets a bit slower, and the gradients are exactly the same.

```python
from torch.utils.checkpoint import checkpoint

x = checkpoint(block, x, use_reentrant=False)  # instead of: x = block(x)
```

Same thing, other names: **gradient checkpointing** (Hugging Face), **activation recomputation**, **rematerialization** (remat).

> [!NOTE]
> This has nothing to do with saving the model to disk (`torch.save`, `.ckpt` files). Here a "checkpoint" is a tensor kept in memory in the middle of the forward pass.

This page is the understanding part: why activations are kept, what checkpointing does about it, and what it costs. The code is on the next page, [API & Usage](./02-api-and-usage.md).

---

## Why autograd keeps activations at all

From the [backward pass notes](../../01-concepts/03-hooks.md#backward-pass): every layer turns the incoming gradient into two gradients, and each one is

\\[ \text{gradient} = \text{upstream gradient} \times \text{local derivative} \\]

The local derivative comes from the layer's own forward math, and it almost always contains **values from the forward pass**. Take one layer \\( y = W h \\):

\\[ \frac{\partial L}{\partial W} = \frac{\partial L}{\partial y} \cdot h \qquad \frac{\partial L}{\partial h} = \frac{\partial L}{\partial y} \cdot W \\]

- The **parameter gradient** needs \\( h \\), the layer's **input**.
- The **input gradient** needs \\( W \\), the weight.

Backward runs long after forward, so \\( h \\) must still be in memory by then. Autograd makes sure of that: when it records an op in the graph, it stores the tensors that op's derivative will need inside the op's `grad_fn`. These are the **saved tensors**, and you can look at them:

```python
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)

h = w * x
print(h.grad_fn._saved_other)  # tensor(2.)   x is kept: dh/dw = x
print(h.grad_fn._saved_self)   # None         w is not kept: x needs no gradient, so dh/dx is never computed

r = torch.relu(h)
print(r.grad_fn._saved_result)  # tensor(6., grad_fn=<ReluBackward0>)   the output is kept: the derivative is (result > 0)
```

What an op saves depends on its derivative:

| Op | Saved for backward | Why |
|---|---|---|
| `nn.Linear` (`addmm`) | its input, the weight | \\( \partial y / \partial W = \\) input, \\( \partial y / \partial h = W \\) |
| `a * b`, `a @ b` | both operands | each one is the derivative w.r.t. the other |
| `relu`, `tanh`, `sigmoid`, `softmax` | its **output** | the derivative is written in terms of the output |
| `gelu` | its **input** | the derivative needs the input |
| `LayerNorm` | input, mean, 1/std, weight | |
| dropout | the mask | it is a multiply by the mask |
| `a + b`, `sum`, `view` | nothing | the derivative is a constant (1) or just a reshape |

So "the activations" that fill up memory are exactly this: **inputs and outputs of ops, kept alive by the graph from the moment they are produced until backward has used them.** Weights are in the list too, but they exist anyway. Activations are the extra cost.

---

## The memory problem

Every op in every layer saves something, and nothing is released until backward reaches it. Backward starts from the **last** layer, so at the end of the forward pass everything from every layer is alive at once:

```text
forward   block 1 -> block 2 -> ... -> block N -> loss
saved     [ A ]      [ A ]             [ A ]              all N alive here: the peak
backward                                           block N -> ... -> block 2 -> block 1
freed                                              [ A ]             [ A ]      [ A ]
```

Activation memory = `layers x (batch x sequence x hidden) x a few tensors per layer`. For large models this is much more than the weights, and it is what causes the out-of-memory error when you raise the batch size or the sequence length.

---

## The idea

A block's activations are a pure function of **the block's input and its weights**. So they do not have to be stored. They can be computed again.

Forward, for a checkpointed block:

1. Run the block as usual.
2. Tell autograd **not** to keep what the ops inside save.
3. Keep the block's **input** (and the output goes on to the next block as usual).

Backward, when the gradient arrives at that block:

1. Run the block's forward **again** from the saved input. Now its activations exist.
2. Do the normal backward through the block.
3. Free the activations, then move on to the block before it.

```text
forward   block 1 -> block 2 -> ... -> block N -> loss
saved     [in]       [in]              [in]              only the inputs: small

backward  block N: recompute [ A ] -> backward -> free
          ...
          block 1: recompute [ A ] -> backward -> free   one block's activations alive at a time
```

**Why the input must be saved:** it is the starting point of the recomputation. Without it, getting a block's activations back would mean running the whole network again from the first layer. The saved inputs are the "checkpoints": points from which the forward pass can be restarted.

**Why the gradients are exact:** the recomputation runs the same ops on the same input with the same weights, so it produces the same activations. Nothing is approximated.

The same step, measured (the `DeepNet` defined [on the next page](./02-api-and-usage.md#a-model-with-a-switch), batch of 4096, CPU):

<img src="images/activation_memory_timeline.png" alt="Process memory over one training step. Without checkpointing memory climbs to 497 MB during the forward pass and falls during backward. With every block checkpointed it stays under 100 MB, with one small bump per block during backward, and the step takes longer." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own measurement (process memory above baseline, torch 2.15 on CPU), plotted with matplotlib.*

- **Blue**: memory climbs through the whole forward pass and is only released during backward.
- **Orange**: the forward pass keeps almost nothing. During backward there is one bump per block: recompute, use, free.
- The orange line is longer: the extra forward passes cost time.

---

## What it costs

Let a network have \\( N \\) blocks. Each block saves \\( A \\) bytes of activations, and its input is \\( a \\) bytes (\\( a \\) is much smaller than \\( A \\)).

| | No checkpointing | Every block checkpointed |
|---|---|---|
| Kept at the end of forward | \\( N \cdot A \\) | \\( N \cdot a \\) |
| Peak (during backward) | \\( N \cdot A \\) | \\( N \cdot a + A \\) |
| Forward passes per step | 1 | 2 |

- **Memory.** The peak is all the block inputs plus **one** block's activations. It still grows with depth, but with the small \\( a \\) instead of \\( A \\).
- **Time.** One extra forward pass. A backward pass costs about two forward passes, so a step goes from about 3 units to 4: roughly **20-35% slower**. Less when the tail of each block is skipped ([early stop](./02-api-and-usage.md#early-stop)) or when the GPU is waiting on something else anyway.
- **Accuracy.** No change.

Measured on the `DeepNet` from the [next page](./02-api-and-usage.md#a-model-with-a-switch) (12 blocks, \\( A \\) = 40 MB, \\( a \\) = 4 MB):

| | Kept after forward | Peak | Step time |
|---|---|---|---|
| No checkpointing | 476 MB | 497 MB | 1.00x |
| Every block | 44 MB | 100 MB | 1.15x |
| Every 2nd block | 260 MB | 280 MB | 1.09x |

The numbers are process memory, each configuration in a fresh process, on CPU. Step times on a shared CPU are noisy: read them as "a little slower", not as exact.

---

## References

- [`torch.utils.checkpoint` documentation (2.15)](https://docs.pytorch.org/docs/2.15/checkpoint.html)
- [Hooks, Backward Pass & retain_graph](../../01-concepts/03-hooks.md): the backward pass this page builds on
- [Core Autograd](../../01-concepts/04-core-autograd.md): `grad_fn` and the graph
