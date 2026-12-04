# LR Schedulers

A scheduler changes the optimizer's learning rate during training.

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

for epoch in range(10):
    ...               # train one epoch
    scheduler.step()  # update the learning rate
```

---

## Why

One fixed learning rate is a compromise. A large one makes fast progress but cannot settle, a small one settles but is slow.

- **Decay**: start large to find a good region quickly, end small to settle into it.
- **Warmup**: at the very start the weights are random and the optimizer's statistics are empty, so large steps are unreliable. Start near zero and ramp up over the first few percent of training.

The usual shape is warmup followed by decay.

---

## How a scheduler works

A scheduler wraps the optimizer. Each call to `scheduler.step()` computes the next learning rate and writes it into `optimizer.param_groups[i]["lr"]`.

Read the current learning rate:

```python
print(scheduler.get_last_lr())           # list, one value per param group
print(optimizer.param_groups[0]["lr"])   # works with every scheduler
```

### Per epoch or per step

A scheduler does not know what an epoch is. It only counts calls to `scheduler.step()`. **You** choose the unit, and its arguments (`T_max`, `step_size`, `total_steps`) must be in that unit.

| | Call `scheduler.step()` | Size it with |
|---|---|---|
| Per epoch | once per epoch | number of epochs |
| Per step | after every `optimizer.step()` | `epochs * len(train_loader)` |

Per step is smoother, and it is what warmup needs.

---

## Common schedulers

The examples use a base learning rate of `0.1` and show the learning rate at each call, with this helper:

```python
def show(make_scheduler, n):
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    sched = make_scheduler(opt)
    lrs = []
    for _ in range(n):
        lrs.append(round(opt.param_groups[0]["lr"], 5))
        opt.step()
        sched.step()
    print(lrs)
```

### StepLR

Multiply the learning rate by `gamma` every `step_size` calls.

```python
from torch.optim.lr_scheduler import StepLR

show(lambda opt: StepLR(opt, step_size=2, gamma=0.1), n=6)
# [0.1, 0.1, 0.01, 0.01, 0.001, 0.001]
```

`MultiStepLR(opt, milestones=[30, 60], gamma=0.1)` is the same idea with drops at chosen points.

### ConstantLR

Multiply the learning rate by a fixed `factor` for the first `total_iters` calls, then go back to the base learning rate. The name is a little misleading: it is constant in two flat pieces, with one jump.

```python
from torch.optim.lr_scheduler import ConstantLR

show(lambda opt: ConstantLR(opt, factor=0.5, total_iters=3), n=6)
# [0.05, 0.05, 0.05, 0.1, 0.1, 0.1]
```

The defaults are `factor=1/3` and `total_iters=5`. Two uses:

- **A crude warmup**: a few calls at a lower learning rate, then the full one. `LinearLR` is the smoother version.
- **A flat piece inside `SequentialLR`**: with `factor=1.0` it just holds the base learning rate, for example between a warmup and a decay ([shown below](#warmup--cosine)).

If you want one learning rate for the whole run, you do not need a scheduler at all.

### CosineAnnealingLR

Follow half a cosine wave from the base learning rate down to `eta_min` (default 0) over `T_max` calls. Slow at the start, fast in the middle, slow at the end.

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

show(lambda opt: CosineAnnealingLR(opt, T_max=5), n=6)
# [0.1, 0.09045, 0.06545, 0.03455, 0.00955, 0.0]
```

### Warmup + cosine

`LinearLR` ramps the learning rate linearly. `SequentialLR` runs one scheduler after another, switching at the `milestones`.

```python
from torch.optim.lr_scheduler import LinearLR, SequentialLR

show(
    lambda opt: SequentialLR(
        opt,
        schedulers=[
            LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=3),  # warmup: 3 calls
            CosineAnnealingLR(opt, T_max=7),                                 # decay: 7 calls
        ],
        milestones=[3],
    ),
    n=10,
)
# [0.01, 0.04, 0.07, 0.1, 0.09505, 0.08117, 0.06113, 0.03887, 0.01883, 0.00495]
```

This is the most common schedule for transformers.

To keep the peak learning rate for a while before decaying, put a `ConstantLR` with `factor=1.0` in the middle:

```python
show(
    lambda opt: SequentialLR(
        opt,
        schedulers=[
            LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=3),  # warmup: 3 calls
            ConstantLR(opt, factor=1.0, total_iters=3),                      # hold: 3 calls
            CosineAnnealingLR(opt, T_max=4),                                 # decay: 4 calls
        ],
        milestones=[3, 6],
    ),
    n=10,
)
# [0.01, 0.04, 0.07, 0.1, 0.1, 0.1, 0.1, 0.08536, 0.05, 0.01464]
```

### OneCycleLR

Warmup and decay in one scheduler: ramp up to `max_lr`, then anneal down to almost zero. It must be stepped **per step**, and it needs the total number of steps.

```python
from torch.optim.lr_scheduler import OneCycleLR

show(lambda opt: OneCycleLR(opt, max_lr=0.1, total_steps=10), n=10)
# [0.004, 0.052, 0.1, 0.09505, 0.08117, 0.06113, 0.03887, 0.01883, 0.00495, 0.0]
```

`pct_start=0.3` (default) is the fraction of steps spent ramping up.

### Summary

| Scheduler | Shape | Usual unit |
|---|---|---|
| `StepLR`, `MultiStepLR` | Drops by `gamma` at fixed points | epoch |
| `ConstantLR` | Flat at `lr * factor`, then flat at `lr` | either |
| `CosineAnnealingLR` | Smooth decay to `eta_min` | either |
| `LinearLR` + `SequentialLR` | Warmup, then any decay | step |
| `OneCycleLR` | Warmup and decay built in | step only |
| `ReduceLROnPlateau` | Drops when a metric stops improving | validation check |

### Which one to use

Rules of thumb, not laws. They describe what is typically done, and the best choice still depends on the model and the data.

| Situation | Typical choice |
|---|---|
| Transformers, or anything trained with Adam / AdamW from scratch | Linear warmup + cosine decay, per step |
| Fine-tuning a pretrained model | Short linear warmup, then linear or cosine decay to 0, with a small base learning rate |
| CNNs trained with SGD + momentum | `MultiStepLR` (the classic recipe), or cosine |
| A fixed, short training budget and you want to converge fast | `OneCycleLR` |
| You do not know how long training will take, or the loss curve is hard to predict | `ReduceLROnPlateau` |
| Debugging, quick experiments, small models with Adam | No scheduler |
| Want the peak learning rate held for a while | `ConstantLR(factor=1.0)` between warmup and decay |

When unsure, start with warmup + cosine. It works well in most setups and has only one thing to tune, the warmup length (a few percent of the total steps).

---

## ReduceLROnPlateau

Different from all the others: it does not follow a fixed curve. It watches a metric and lowers the learning rate when the metric **stops improving**. So its `step()` needs the metric.

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
scheduler.step(val_loss)
```

### How it works

It keeps the best value seen so far and counts the checks that did not beat it ("bad checks"). When the count goes **above** `patience`, it multiplies the learning rate by `factor` and resets the count.

```text
lr=0.1, factor=0.5, patience=2

check       1     2     3     4     5     6     7     8
val_loss    0.90  0.70  0.65  0.66  0.67  0.66  0.60  0.61
best        0.90  0.70  0.65  0.65  0.65  0.65  0.60  0.60
bad checks  0     0     0     1     2     3     0     1
lr          0.1   0.1   0.1   0.1   0.1   0.05  0.05  0.05
                                          ▲
                                          3 bad checks > patience 2: lr * 0.5
```

`patience=2` means: tolerate 2 bad checks, reduce on the 3rd.

### Arguments

| Argument | Default | Meaning |
|---|---|---|
| `mode` | `"min"` | `"min"` for a loss, `"max"` for accuracy. |
| `factor` | `0.1` | `new_lr = lr * factor`. |
| `patience` | `10` | Bad checks to tolerate before reducing. |
| `threshold` | `1e-4` | How much better than the best a value must be to count as an improvement. |
| `cooldown` | `0` | Checks to wait after a reduction before counting bad checks again. |
| `min_lr` | `0` | Never go below this. |

---

## PyTorch

Uses the [setup](./intro.md#setup-used-by-the-snippets) from the section intro.

### Per epoch

```python
epochs = 5
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

for epoch in range(epochs):
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()

    scheduler.step()  # once per epoch
    print(epoch, scheduler.get_last_lr())
```

### Per step, with warmup

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

epochs = 5
total_steps = epochs * len(train_loader)
warmup_steps = int(0.05 * total_steps)

scheduler = SequentialLR(
    optimizer,
    schedulers=[
        LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps),
        CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps),
    ],
    milestones=[warmup_steps],
)

for epoch in range(epochs):
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
        scheduler.step()  # every batch
```

### ReduceLROnPlateau

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

for epoch in range(10):
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()

    val_loss = evaluate()
    scheduler.step(val_loss)  # pass the metric, once per validation
    print(f"epoch {epoch}: val_loss={val_loss:.4f} lr={optimizer.param_groups[0]['lr']}")
```

- Step it once per **validation**, never per batch. Per batch would use up `patience` in a few batches.
- Monitor a **validation** metric. The training loss keeps improving while the model overfits.

### Saving the scheduler

A scheduler has state (its step count, and for `ReduceLROnPlateau` the best value and the bad-check count). Save and restore it when resuming, or the schedule restarts from the beginning.

```python
state = scheduler.state_dict()
scheduler.load_state_dict(state)
```

---

## Lightning

To be done.

---

## Gotchas

- **Order.** Call `optimizer.step()` before `scheduler.step()`. The other way round skips the first value of the schedule, and PyTorch warns about it.
- **Wrong unit.** A scheduler sized in epochs (`T_max=10`) but stepped every batch finishes its whole schedule in 10 batches. Nothing errors.
- **`CosineAnnealingLR` does not stop at `T_max`.** It is periodic: stepped further, the learning rate climbs back up.
- **`OneCycleLR` raises when stepped more than `total_steps` times.**
- **Gradient accumulation.** A "step" is an optimizer step. With accumulation over 4 batches, `total_steps` is `batches / 4`.
- **`ReduceLROnPlateau` with the wrong `mode`.** With `mode="min"` on an accuracy, every improvement counts as a bad check and the learning rate collapses.
- **`ReduceLROnPlateau` cannot go inside `SequentialLR`**, because its `step()` needs a metric. For warmup, step a `LinearLR` per batch for the first steps yourself, then start calling the plateau scheduler.
- **Plot it first.** Run the schedule on a dummy optimizer (like `show` above) before training. It costs nothing and catches unit mistakes.
