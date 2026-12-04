# Gradient Clipping

Cap the size of the gradient before the optimizer uses it, so that one bad batch cannot throw the weights far away.

```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

---

## Why

The update is `weights -= lr * gradient`. Most of the time the gradient has a reasonable size. Sometimes it does not:

- a batch with an outlier or a very long sequence,
- a sharp region of the loss surface, common early in training,
- gradients multiplying through many layers or time steps (**exploding gradients**, typical for RNNs and transformers).

One gradient that is 100x larger than usual gives a step 100x larger than usual. The loss spikes or becomes `NaN`, and the progress so far is lost.

```text
step        1     2     3     4      5     6
grad norm   0.8   1.1   0.9   87.0   1.0   0.7
                              ▲
                              without clipping: a step 87x too large
                              with max_norm=1:  rescaled to norm 1.0
```

Clipping limits **how far** one step can go. Normal steps pass through untouched.

---

## The two APIs

| | By norm | By value |
|---|---|---|
| Function | `clip_grad_norm_(params, max_norm)` | `clip_grad_value_(params, clip_value)` |
| Limits | The length of the whole gradient vector | Each element separately |
| Direction of the update | Preserved | Changed |
| Use | The default choice | Rarely |

Both live in `torch.nn.utils`. The trailing underscore means **in place**: they rewrite `p.grad`.

---

## What happens to the numbers

Take a gradient with two elements:

```text
g = [3.0, 4.0]
```

### Clip by norm, `(let's say), max_norm=1.0`

1. Compute the L2 norm (the length of the vector):

   \\[ \lVert g \rVert = \sqrt{3^2 + 4^2} = 5 \\]

2. The norm (5) is above `max_norm` (1), so scale **every** element by `max_norm / norm = 1 / 5`:

   \\[ g = [3.0, 4.0] \times \frac{1}{5} = [0.6, 0.8] \\]

3. The new norm is exactly `max_norm`:

   \\[ \sqrt{0.6^2 + 0.8^2} = 1 \\]

If the norm had been below `max_norm`, nothing would change.

Every element is multiplied by the **same** factor. The ratio between them is still 3 : 4, so the gradient points in the same direction. Only its length changed.

The general rule, with \\( c \\) as `max_norm`:

\\[ g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g \rVert}\right) \\]

```python
# sample implementation
import numpy as np

def gradient_clipping_algorithm(gradients: np.ndarray, max_norm: float) -> np.ndarray:
    norm = np.linalg.norm(gradients)
    if norm > max_norm:
        gradients = gradients * (max_norm / norm)
    return gradients
```

### Clip by value, `clip_value=0.5`

Clamp each element to the range `[-0.5, 0.5]`, independently of the others:

```text
g = [3.0, 4.0]   ->   [0.5, 0.5]
```

The ratio was 3 : 4 and is now 1 : 1. The direction **changed**.

### Side by side

```text
gradient              [ 3.0,  -4.0,  0.1]     norm = 5.0

by norm,  max = 1.0   [ 0.6,  -0.8,  0.02]    all scaled by 1/5, same direction
by value, max = 0.5   [ 0.5,  -0.5,  0.1]     large elements clamped, small one untouched
```

### The norm is global

A model has many parameter tensors. `clip_grad_norm_` treats **all** their gradients as one long vector and computes **one** norm for the whole model, not one per layer.

```python
a = torch.zeros(2, requires_grad=True)
b = torch.zeros(2, requires_grad=True)
a.grad = torch.tensor([3.0, 0.0])
b.grad = torch.tensor([0.0, 4.0])

total_norm = torch.nn.utils.clip_grad_norm_([a, b], max_norm=1.0)

print(total_norm)  # tensor(5.)   sqrt(3^2 + 4^2), the norm before clipping
print(a.grad)      # tensor([0.6000, 0.0000])
print(b.grad)      # tensor([0.0000, 0.8000])
```

Both tensors are scaled by the same `1/5`, even though `a` alone has norm 3 and `b` alone has norm 4.

---

## PyTorch

Uses the [setup](./intro.md#setup-used-by-the-snippets) from the section intro.

Clip **after** `backward()` (the gradients must exist) and **before** `step()` (the optimizer must see the clipped ones).

```python
for x, y in train_loader:
    x, y = x.to(device), y.to(device)

    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
```

- It returns the total norm **before** clipping. Log it.
- It only clips the parameters you pass. Pass the same ones the optimizer updates.

By value, same place in the loop:

```python
    loss.backward()
    torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
    optimizer.step()
```

### Choosing `max_norm`

`max_norm` should sit a little above the gradient norm of a healthy step, so normal steps pass through and only spikes are cut. `1.0` is a common starting point, but the right value depends on the model.

Measure first. `max_norm=float("inf")` returns the norm and clips nothing:

```python
grad_norms = []
for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
    grad_norms.append(norm.item())
    optimizer.step()

norms = torch.tensor(grad_norms)
print(f"median={norms.median():.3f}  p90={norms.quantile(0.9):.3f}  max={norms.max():.3f}")
```

Then set `max_norm` near the typical value, or around the 90th percentile.

### With AMP

With fp16 [mixed precision](./01-mixed-precision.md), `GradScaler` multiplies the loss by a large factor (for example 65536). After `scaler.scale(loss).backward()`, every `p.grad` is 65536x too large. Clipping those to `max_norm=1.0` would clip every step, by a huge factor.

**Unscale first, then clip:**

```python
use_amp = device == "cuda"
scaler = torch.amp.GradScaler(device, enabled=use_amp)

for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()

    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        loss = loss_fn(model(x), y)

    scaler.scale(loss).backward()   # gradients are scaled
    scaler.unscale_(optimizer)      # divide p.grad by the scale factor, in place
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)          # knows unscale_ was already called, does not unscale twice
    scaler.update()
```

- Call `unscale_` at most once per optimizer step. A second call raises a `RuntimeError`.
- With **bf16** there is no scaler, so there is nothing to unscale. Clip as in the plain loop.

---

## Lightning

To be done.

---

## Gotchas

- **Order.** `backward()`, then `unscale_` (fp16 AMP only), then clip, then `step()`. Clipping before `backward()` does nothing useful.
- **Clipping does not fix `NaN`.** If the loss is already `NaN` or `inf`, so are the gradients, and scaling `NaN` gives `NaN`. Clipping prevents the explosion, it cannot recover after it. Pass `error_if_nonfinite=True` to `clip_grad_norm_` to raise instead of continuing silently.
- **Clipped on every step.** If almost every step is clipped, `max_norm` is too low for this model. The step size is then `lr * max_norm` no matter what the gradient is, and `max_norm` acts as a second learning rate. Track the fraction of steps where `grad_norm > max_norm`. A few percent is healthy.
- **With gradient accumulation, clip once**, on the accumulated gradient, right before `optimizer.step()`. Not after every `backward()`.
- **Per-layer clipping is a different thing.** Calling `clip_grad_norm_` once per layer gives each layer its own budget and changes the direction of the overall update. One call with all parameters is the standard.
