# Expert Parallelism

For mixture-of-experts (MoE) models. The experts of a layer are spread over the GPUs, and every token is sent to the GPUs that hold the experts it was routed to.

```text
tokens -> router -> all_to_all (dispatch) -> each rank runs its own experts -> all_to_all (combine) -> weighted sum
```

Read the pages in order. Each one builds on the one before.

- [How It Works](./01-how-it-works.md): a mixture-of-experts layer in a few lines, why its experts are spread over the ranks, and the round trip of a token: dispatch, compute, combine.
- [From Scratch](./02-from-scratch.md): a complete expert-parallel layer built on `all_to_all`, checked against a single process, forward and backward. Core PyTorch has no API for this, so this page is the reference.
- [In Practice & Gotchas](./03-in-practice-and-gotchas.md): how TorchTitan does it, where expert parallelism sits in the device mesh, load imbalance and the other things that go wrong.
