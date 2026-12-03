# Mixed Precision (AMP)

Run most of the forward pass in a 16-bit float type instead of 32-bit. On a GPU this is typically much faster and uses about half the activation memory, for the same accuracy.

```python
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = loss_fn(model(x), y)
```

AMP stands for **automatic mixed precision**:

- **mixed**: not everything is 16-bit. The weights stay `float32`, and numerically fragile ops (softmax, losses, large sums) are kept in `float32`.
- **automatic**: PyTorch picks the dtype for each op inside the `autocast` block. You do not cast anything yourself.

---

## Why

- **Speed.** GPUs with tensor cores multiply 16-bit matrices several times faster than 32-bit ones.
- **Memory.** Activations take half the space, so a larger batch or model fits.
- **Accuracy is unchanged.** Training is noisy already, and the weights are still stored and updated in `float32`.

---

## fp16 vs bf16

There are two 16-bit types. Both have 16 bits, they spend them differently.

| | `float32` | `float16` (fp16) | `bfloat16` (bf16) |
|---|---|---|---|
| Exponent bits (range) | 8 | 5 | **8** |
| Mantissa bits (precision) | 23 | **10** | 7 |
| Largest value | ~3.4e38 | **65,504** | ~3.4e38 |
| Smallest positive value | ~1e-45 | **~6e-8** | ~1e-45 |
| Needs `GradScaler` | no | **yes** | no |

`float16` has a small range. Values outside it are lost:

```python
print(torch.tensor(70000.0).half())      # tensor(inf, dtype=torch.float16)      overflow
print(torch.tensor(1e-8).half())         # tensor(0., dtype=torch.float16)       underflow
print(torch.tensor(1e-8).bfloat16())     # tensor(1.0012e-08, dtype=torch.bfloat16)
```

- **fp16** works on any GPU with tensor cores, but needs a `GradScaler` because of the underflow (next section).
- **bf16** has the range of `float32`, so nothing underflows and no scaler is needed. It needs a newer GPU (NVIDIA Ampere and later: A100, RTX 30xx and up). Check with `torch.cuda.is_bf16_supported()`.

Prefer bf16 when the GPU supports it.

---

## Why fp16 needs a GradScaler

Gradients are often tiny, like `1e-9`. `float16` cannot hold anything below ~`6e-8`, so those gradients become **exactly zero** and the layers that own them stop learning.

`GradScaler` works around it:

1. Multiply the **loss** by a large factor (it starts at `65536`). By the chain rule, every gradient is multiplied by the same factor.
2. Before the optimizer step, **divide** the gradients by that factor again. This happens in `float32`, where small values are fine.
3. If a gradient came out as `inf` or `NaN` (the factor was too large), **skip** this optimizer step and halve the factor. Otherwise grow it slowly.

```text
true gradient          1e-9      below the fp16 minimum: would become 0
scaled by 65536        6.5e-5    fits in fp16
unscaled in float32    1e-9      the optimizer sees the true value
```

---

## The two APIs

| API | What it does |
|---|---|
| `torch.autocast(device_type, dtype)` | Context manager. Ops inside it run in the 16-bit `dtype` where that is safe. |
| `torch.amp.GradScaler(device)` | Scales the loss and unscales the gradients. Only for fp16. |

> [!NOTE]
> `torch.cuda.amp.autocast()` and `torch.cuda.amp.GradScaler()` are the old, deprecated names for the same things.

---

## PyTorch

Uses the [setup](./intro.md#setup-used-by-the-snippets) from the section intro.

### fp16 with GradScaler

```python
use_amp = device == "cuda"
scaler = torch.amp.GradScaler(device, enabled=use_amp)

for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()

    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        loss = loss_fn(model(x), y)

    scaler.scale(loss).backward()  # backward on the scaled loss
    scaler.step(optimizer)         # unscale the gradients, then optimizer.step() (or skip it)
    scaler.update()                # adjust the scale factor for the next step
```

Three lines change compared to a plain loop:

| Plain | fp16 AMP |
|---|---|
| `loss.backward()` | `scaler.scale(loss).backward()` |
| `optimizer.step()` | `scaler.step(optimizer)` |
| | `scaler.update()` |

- `enabled=use_amp` turns both `autocast` and the scaler into no-ops on CPU, so the same loop runs everywhere.
- `backward()` is called **outside** the `autocast` block.
- The model and the inputs stay `float32`. Do not call `model.half()`.

### bf16, no scaler

```python
use_amp = device == "cuda"

for x, y in train_loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()

    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
        loss = loss_fn(model(x), y)

    loss.backward()
    optimizer.step()
```

### Validation and inference

Use `autocast` for the speed and memory. No scaler, since there is no backward pass.

```python
model.eval()
with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
    for x, y in val_loader:
        logits = model(x.to(device))
model.train()
```

### With gradient clipping

After `scaler.scale(loss).backward()` the gradients are still multiplied by the scale factor. Unscale them before clipping:

```python
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
```

The full loop and the reason are on the [Gradient Clipping](./02-gradient-clipping.md#with-amp) page.

### Saving the scaler

The scaler has state (the current scale factor). Save and restore it with the model and optimizer when resuming training.

```python
state = scaler.state_dict()
scaler.load_state_dict(state)
```

---

## Lightning

To be done.

---

## Gotchas

- **`device_type` is a string**, `"cuda"` or `"cpu"`, not a `torch.device`. With a device object, pass `device.type`.
- **`binary_cross_entropy` raises under autocast.** `F.binary_cross_entropy` and `nn.BCELoss` are unsafe in fp16. Use `F.binary_cross_entropy_with_logits` / `nn.BCEWithLogitsLoss` on the raw logits.
- **Constants that overflow fp16.** A mask value like `-1e9` becomes `-inf` in fp16 and can turn into `NaN`. Use `torch.finfo(t.dtype).min` instead. An `eps` like `1e-8` underflows to `0` and no longer protects a division.
- **Outputs are 16-bit.** Tensors produced inside `autocast` stay `float16` / `bfloat16` after the block. Call `.float()` before sensitive math on them.
- **Force `float32` for one fragile piece** by nesting a disabled block and casting the inputs:

  ```python
  with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
      logits = model(x)
      with torch.autocast(device_type=device, enabled=False):
          loss = loss_fn(logits.float(), y)
  ```

- **Skipped steps and schedulers.** When `scaler.step` skips the optimizer step, a per-step LR scheduler stepped right after it triggers a "`lr_scheduler.step()` before `optimizer.step()`" warning. It is rare and mostly happens in the first few steps.
- **No speedup?** AMP only speeds up GPU compute. If data loading is the bottleneck, or the model is tiny, nothing changes.
