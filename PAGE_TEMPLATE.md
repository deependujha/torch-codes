# Example Page

One or two sentences: what this is and when you need it.

```python
# the shortest snippet that shows the whole idea
loss.backward()
optimizer.step()
```

---

## Why

- What problem it solves.
- What goes wrong without it.

Diagrams and step-by-step traces go in a `text` block:

```text
step      1     2     3
value     0.8   1.1   0.9
```

Math: inline \\( x^2 \\), or on its own line:

\\[ y = \frac{a}{b} \\]

---

## PyTorch

```python
import torch

x = torch.randn(4, 20)
print(x.shape)
```

- A note on a line that is easy to get wrong.
- Another one.

---

## Lightning

```python
import lightning as L

trainer = L.Trainer(max_epochs=1)
```

| PyTorch | Lightning |
|---|---|
| what you write by hand | the flag or hook that replaces it |

---

## Gotchas

- **Short name of the mistake.** What happens and how to avoid it.

> [!NOTE]
> Extra context.

> [!TIP]
> A recommendation.

> [!WARNING]
> Something that fails silently.

Link to another page: [Section intro](./intro.md).
