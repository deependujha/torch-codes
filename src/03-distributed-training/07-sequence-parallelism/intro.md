# Sequence Parallelism

An add-on to [tensor parallelism](../06-tensor-parallelism/intro.md). TP shares the work **inside** attention and the MLP, but **between** them every rank still holds the full activations. Sequence parallelism cuts those along the sequence dim, so each rank keeps only its part of the tokens there.

```python
plan = {
    "attn_norm": SequenceParallel(),                                   # works on a piece of the sequence
    "attn": PrepareModuleInput(input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)),   # all_gather
    "attn.wo": RowwiseParallel(output_layouts=Shard(1)),               # reduce_scatter instead of all_reduce
}
```

<img src="images/sp_block.svg" alt="One transformer block on 4 ranks with tensor and sequence parallelism. The norms and the residual stream hold a quarter of the sequence on every rank. Before the column-wise layers an all_gather brings the whole sequence together. After the row-wise layer a reduce_scatter leaves every rank with a quarter of the sequence again." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own diagram.*

Read the tensor parallelism pages first. Then:

- [How It Works](./01-how-it-works.md): what TP leaves full-size, why those tensors can be cut along the sequence, and why it costs no extra communication.
- [Usage & Gotchas](./02-usage-and-gotchas.md): the plan entry by entry, a check against a single device, and what goes wrong.
