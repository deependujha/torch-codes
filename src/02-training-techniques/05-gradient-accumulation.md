# Gradient Accumulation

Run several small batches, let their gradients add up in `.grad`, and call `optimizer.step()` once. The update is the same as for one large batch, but only one small batch is in memory at a time.

```python
accum_steps = 4  # 4 batches of 32 -> one update, as if the batch was 128

for i, (x, y) in enumerate(train_loader):
    loss = loss_fn(model(x), y) / accum_steps
    loss.backward()                  # adds to .grad
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

\\[ \text{effective batch size} = \text{batch size} \times \text{accum\_steps} \\]

---

## Why

- **The batch you want does not fit in memory.** Memory is set by the batch that goes through the model, not by how many batches feed one update.
- **Small batches give noisy gradients.** With a batch of 2 or 4 (large images, long sequences) training can be unstable. Accumulating gives the smoother gradient of a large batch.
- **To reproduce a recipe.** A paper trained with batch 1024 and your GPU fits 128: use `accum_steps = 8` and keep the paper's learning rate and schedule.

What it does **not** do: make training faster. The same number of samples go through the model. There are just fewer optimizer steps.

---

## Why it works

Two facts.

**1. `backward()` adds to `.grad`, it does not overwrite.** (Shown in the [hooks notes](../01-concepts/03-hooks.md#what-retain_graphtrue-changes).) That is why a normal loop needs `optimizer.zero_grad()`. Leave it out and the gradients of several batches sum up.

**2. The gradient of a large batch is the average of the gradients of its parts.** A loss with `reduction="mean"` is an average over samples. Split a batch of 128 into 4 batches of 32:

\\[ \nabla L_{128} = \frac{1}{4} \left( \nabla L_{32}^{(1)} + \nabla L_{32}^{(2)} + \nabla L_{32}^{(3)} + \nabla L_{32}^{(4)} \right) \\]

`.grad` gives the **sum** of the four, and the large batch needs the **average**. Dividing each loss by `accum_steps` turns one into the other.

Checked, with the [setup](./intro.md#setup-used-by-the-snippets) from the section intro:

```python
xb, yb = train_loader.dataset[:128]  # the first 128 samples
xb, yb = xb.to(device), yb.to(device)

# one batch of 128
model.zero_grad()
loss_fn(model(xb), yb).backward()
big = [p.grad.clone() for p in model.parameters()]

# four batches of 32, accumulated
model.zero_grad()
for i in range(4):
    part = slice(i * 32, (i + 1) * 32)
    loss = loss_fn(model(xb[part]), yb[part]) / 4
    loss.backward()

print(all(torch.allclose(a, p.grad, atol=1e-7) for a, p in zip(big, model.parameters())))  # True
```

The gradient is the same, so the optimizer cannot tell the difference. This holds for any optimizer, including Adam.

---

## PyTorch

### The loop

```python
accum_steps = 4

model.train()
optimizer.zero_grad()
for i, (x, y) in enumerate(train_loader):
    x, y = x.to(device), y.to(device)

    loss = loss_fn(model(x), y) / accum_steps
    loss.backward()

    if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
        optimizer.step()
        optimizer.zero_grad()
```

Compared to a plain loop:

| Plain | With accumulation |
|---|---|
| `loss = loss_fn(model(x), y)` | `loss = loss_fn(model(x), y) / accum_steps` |
| `optimizer.step()` every batch | every `accum_steps` batches |
| `optimizer.zero_grad()` every batch | only after a step |

- **`(i + 1) == len(train_loader)`** flushes the last, incomplete group. Without it, the leftover gradients of this epoch stay in `.grad` and get mixed into the first update of the next epoch.
- **Optimizer steps per epoch** = `ceil(len(train_loader) / accum_steps)`. Here: 28 batches, `accum_steps = 4`, 7 steps.
- **To log the real loss**, undo the division: `loss.item() * accum_steps`.

### The leftover group

When the number of batches is not a multiple of `accum_steps`, the last group is short, and there is no standard for what to divide its loss by. Lightning always divides by `accum_steps`, as the loop above does, so that group's gradient is smaller. Hugging Face's `Trainer` divides by the group's real size (checked in the source of lightning 2.6 and transformers 5.27).

Prefer the same `accum_steps` everywhere: it is simpler, and the difference is one optimizer step per epoch.

### With an LR scheduler

A per-step scheduler counts **optimizer steps**, not batches. Step it together with the optimizer, and size it with the smaller number of steps.

```python
import math

epochs = 2
steps_per_epoch = math.ceil(len(train_loader) / accum_steps)  # 7, not 28
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=epochs * steps_per_epoch)

for epoch in range(epochs):
    optimizer.zero_grad()
    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y) / accum_steps
        loss.backward()

        if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
            optimizer.step()
            scheduler.step()  # with the optimizer, not every batch
            optimizer.zero_grad()
```

Stepping the scheduler every batch would run the schedule `accum_steps` times too fast, and `OneCycleLR` raises once it passes `total_steps`. Warmup lengths given in steps shrink the same way.

### With AMP and gradient clipping

Everything that belongs to the **update** moves inside the `if`: unscale, clip, `scaler.step`, `scaler.update`. Only `backward` runs every batch.

```python
use_amp = device == "cuda"
scaler = torch.amp.GradScaler(device, enabled=use_amp)

optimizer.zero_grad()
for i, (x, y) in enumerate(train_loader):
    x, y = x.to(device), y.to(device)

    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        loss = loss_fn(model(x), y) / accum_steps
    scaler.scale(loss).backward()

    if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # once, on the accumulated gradient
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

- **Clip once per update**, not after every `backward()`. Clipping each small gradient and then summing is a different thing. See [Gradient Clipping](./02-gradient-clipping.md).
- **`scaler.update()` once per update.** The scale factor must stay the same for all batches of one group, because their scaled gradients are summed.

---

## When it is not the same as a large batch

- **The last batch of an epoch is smaller.** Each batch's loss is its own mean, so a batch of 8 gets the same weight as a batch of 32, and its samples count 4 times as much. To be exact, sum the loss and divide by the total number of samples in the group:

  ```python
  import torch.nn.functional as F

  # batches of 32, 32, 32 and 8: 104 samples
  bounds = [0, 32, 64, 96, 104]
  parts = [slice(bounds[k], bounds[k + 1]) for k in range(4)]

  model.zero_grad()
  loss_fn(model(xb[:104]), yb[:104]).backward()
  exact = model[0].weight.grad.clone()

  model.zero_grad()
  for part in parts:
      (loss_fn(model(xb[part]), yb[part]) / 4).backward()
  print(torch.allclose(exact, model[0].weight.grad, atol=1e-6))  # False   the small batch is over-weighted

  model.zero_grad()
  for part in parts:
      (F.cross_entropy(model(xb[part]), yb[part], reduction="sum") / 104).backward()
  print(torch.allclose(exact, model[0].weight.grad, atol=1e-6))  # True
  ```

  In practice the difference is small. `drop_last=True` on the `DataLoader` avoids it. It matters more when batch sizes vary a lot (batches built by token count).

- **BatchNorm.** It normalizes with the statistics of the batch that is in the model, which is still the small one. Accumulation does not give BatchNorm a larger batch:

  ```python
  torch.manual_seed(0)
  bn_model = nn.Sequential(nn.Linear(20, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 2)).to(device)

  bn_model.zero_grad()
  loss_fn(bn_model(xb), yb).backward()
  big_grad = bn_model[0].weight.grad.clone()

  bn_model.zero_grad()
  for i in range(4):
      part = slice(i * 32, (i + 1) * 32)
      (loss_fn(bn_model(xb[part]), yb[part]) / 4).backward()
  print(torch.allclose(big_grad, bn_model[0].weight.grad, atol=1e-6))  # False
  ```

  If the per-step batch is tiny (2-4), BatchNorm is still unstable. Use GroupNorm or LayerNorm there.

- **Losses that compare samples within a batch.** Contrastive losses (CLIP, SimCLR) use the other samples of the batch as negatives. Four batches of 32 give each sample 31 negatives, not 127. Accumulation does not help here.

---

## Gotchas

- **Forgetting to divide the loss.** The gradient is then `accum_steps` times too large. With SGD that is the same as multiplying the learning rate by `accum_steps`. With Adam or AdamW you may not notice: they normalize by the gradient's size, so the update barely changes. Measured for one update with `accum_steps = 4`: SGD's update was 4.0x larger, AdamW's 1.00005x. Divide anyway: clipping thresholds, logged gradient norms and weight decay balance all assume the right scale.
- **`zero_grad()` every batch.** It throws away what was accumulated. It belongs right after `optimizer.step()`.
- **Leftover gradients at the end of an epoch.** If the number of batches is not a multiple of `accum_steps`, flush on the last batch (as in [the loop](#the-loop)). That last group is short: for what to divide its loss by, see [The leftover group](#the-leftover-group).
- **Stepping the scheduler every batch.** Step it with the optimizer. See [With an LR scheduler](#with-an-lr-scheduler).
- **Keep the learning rate of the effective batch.** The optimizer sees a batch of `batch size x accum_steps`. Use the learning rate you would use for that batch, not the one for the small batch.
- **Fewer updates per epoch.** With the same number of epochs the model gets `accum_steps` times fewer updates. That is the same trade as a larger batch.
- **It does not save activation memory per sample.** If a single sample does not fit, accumulation cannot help. Use [mixed precision](./01-mixed-precision.md) or [activation checkpointing](./04-activation-checkpointing/intro.md).

---

## Lightning

A `Trainer` flag does all of the above: it divides the loss, steps the optimizer and the scheduler every N batches, and flushes the last incomplete group.

```python
import lightning as L

trainer = L.Trainer(max_epochs=1, accumulate_grad_batches=4)
```

Checked: with 28 batches, `accumulate_grad_batches=4` gives 7 optimizer steps (`trainer.global_step`) and `5` gives 6, and one accumulated step equals one large-batch step. Do not divide the loss yourself in `training_step`.
