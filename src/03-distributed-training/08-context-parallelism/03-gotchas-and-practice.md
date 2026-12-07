# Gotchas & Practice

Where context parallelism (CP) sits next to sequence parallelism, what goes wrong with the PyTorch API, and how it is used in practice.

Outputs: 4x Tesla T4 (`nccl`), torch 2.15. Uses the [setup](../intro.md#setup-used-by-the-snippets) from the section intro.

---

## Context parallelism vs sequence parallelism

Both cut tensors along the sequence dimension, and the names are easy to mix up. They solve different problems.

| | [Sequence parallelism](../07-sequence-parallelism/intro.md) | Context parallelism |
|---|---|---|
| Comes with | [tensor parallelism](../06-tensor-parallelism/intro.md): it uses the same group of ranks | nothing. Usually combined with FSDP for the weights |
| Where the sequence is split | only between the tensor-parallel parts of a block (norms, dropout, residual) | everywhere, also inside attention |
| What attention sees | the full sequence on every rank | its own queries, plus the keys and values of the others |
| Weights | split by tensor parallelism | not split |
| What it is for | not storing the same activations on every tensor-parallel rank | sequences that are too long for one GPU |

In one line: sequence parallelism removes **copies** that tensor parallelism leaves behind. Context parallelism makes the **sequence itself** fit.

---

## Gotchas

- **It is experimental, and half of it is private.** Only `context_parallel` is exported. `context_parallel_unshard`, `set_rotate_method` and `_cp_options` live in `torch.distributed.tensor.experimental._attention`. Expect changes between releases.
- **GPU only.** The ring versions exist for the CUDA attention kernels. On CPU the first attention call inside the block raised `NotImplementedError: Operator aten._scaled_dot_product_flash_attention_for_cpu.default does not have a sharding strategy registered.`
- **Only `F.scaled_dot_product_attention` is replaced, and only by name.** The API swaps the attribute on `torch.nn.functional`. A function object you grabbed earlier is still the original: it runs plain attention on this rank's tokens alone, and nothing complains.

  ```python
  import torch.nn.functional as F
  from torch.distributed.device_mesh import init_device_mesh
  from torch.distributed.tensor.experimental import context_parallel
  from torch.distributed.tensor.experimental._attention import context_parallel_unshard
  from torch.nn.functional import scaled_dot_product_attention as sdpa  # the original function, bound here

  mesh = init_device_mesh(device, (world_size,))
  torch.manual_seed(0)
  q, k, v = (torch.randn(2, 2, 256, 8, device=device) for _ in range(3))
  reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)

  with context_parallel(mesh, buffers=[q, k, v], buffer_seq_dims=[2, 2, 2]):
      out = sdpa(q, k, v, is_causal=True)  # not the patched one: attention inside my 64 tokens only
      (full,) = context_parallel_unshard(mesh, [out], [2])

  if rank == 0:
      show("no error | equal to one GPU:", torch.allclose(full, reference, atol=1e-5))
  # [rank 0] no error | equal to one GPU: False
  ```

  Call it as `F.scaled_dot_product_attention(...)` inside the model. A hand-written attention (`softmax(q @ k.T) @ v`) is not replaced either.
- **Call `backward()` inside the block.** Leaving the block restores the buffers in place, which breaks the graph that was built from the cut-down ones:

  ```python
  import torch.nn.functional as F
  from torch.distributed.device_mesh import init_device_mesh
  from torch.distributed.tensor.experimental import context_parallel

  mesh = init_device_mesh(device, (world_size,))
  torch.manual_seed(0)
  x = torch.randn(2, 2, 256, 8, device=device)          # stands for the input batch
  w = torch.ones(8, device=device, requires_grad=True)  # stands for the weights

  with context_parallel(mesh, buffers=[x], buffer_seq_dims=[2]):
      out = F.scaled_dot_product_attention(x * w, x * w, x * w, is_causal=True)

  try:
      out.sum().backward()  # too late: the block has ended and x has its full size again
  except RuntimeError as e:
      if rank == 0:
          show("RuntimeError:", str(e).split(" Hint")[0])
  # [rank 0] RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.cuda.FloatTensor [2, 2, 256, 8]] is at version 4; expected version 2 instead.
  ```

- **Everything that depends on the position must be a buffer.** Labels, position ids, masks. The usual trap is a model that builds its position ids itself with `torch.arange(tokens.shape[1])`: inside the block that gives 0-63 on every rank, while rank 3 really holds the tokens 96-159. Nothing fails, the model just trains with wrong positions. Create the position ids outside, for the full sequence, and pass them as a buffer, as in the [training step](./02-usage.md#a-training-step).
- **The tokens on a rank are not contiguous** once load balancing is on (rank 0 held 0-31 and 224-255 above). Do not assume `tokens[:, 0]` is the first token of the sequence. Use `context_parallel_unshard` to get tensors back in the original order.
- **Tokens per rank: keep it a multiple of 64.** With 16 tokens per rank the T4s failed inside the merge step:

  ```python
  import torch.nn.functional as F
  from torch.distributed.device_mesh import init_device_mesh
  from torch.distributed.tensor.experimental import context_parallel

  mesh = init_device_mesh(device, (world_size,))
  torch.manual_seed(0)
  q, k, v = (torch.randn(2, 2, 64, 8, device=device) for _ in range(3))  # 64 tokens: 16 per rank

  try:
      with context_parallel(mesh, buffers=[q, k, v], buffer_seq_dims=[2, 2, 2]):
          F.scaled_dot_product_attention(q, k, v, is_causal=True)
      show("ok")
  except RuntimeError as e:
      show("RuntimeError:", e)
  # [rank 0] RuntimeError: The size of tensor a (32) must match the size of tensor b (16) at non-singleton dimension 2
  # [rank 1] RuntimeError: The size of tensor a (32) must match the size of tensor b (16) at non-singleton dimension 2
  # [rank 2] RuntimeError: The size of tensor a (32) must match the size of tensor b (16) at non-singleton dimension 2
  # [rank 3] RuntimeError: The size of tensor a (32) must match the size of tensor b (16) at non-singleton dimension 2
  ```

  The likely cause: the memory-efficient attention kernel pads its log-sum-exp output to a multiple of 32 tokens (called directly on a T4 it returned 32 values for 16 queries and 64 for 48), and the merge code does not expect the padding. That matches the 32 in the error. With load balancing each rank works on half blocks, so the half must be a multiple of 32: 64 tokens per rank worked. With load balancing off, 32 per rank worked and 24 did not.
- **Load balancing needs the sequence length to divide by `2 x ranks`.** If it does not, the API silently uses contiguous blocks (from the source).
- **Load balancing needs `is_causal=True`.** Bidirectional attention raises `Load balancing requires is_causal=True` unless the private switch is turned off ([example](./02-usage.md#choosing-how-the-blocks-travel)).
- **No `attn_mask`.** The ring kernels raise `NotImplementedError("attn_bias is not supported yet")` for an explicit mask (from the source, not run here). Only `is_causal` is supported.
- **`q`, `k`, `v` must be `(batch, heads, sequence, dim)`.** The sequence dim is hard-coded to 2 for the patched function (from the source).
- **The mesh must be 1D.** With a larger mesh, pass the slice for the CP dim, for example `mesh["cp"]`.
- **The loss and the weight gradients are per-rank parts.** Each rank only has the loss of its own tokens: combine it over the ranks before logging. The weight gradients need DDP or FSDP over the same ranks.
- **It does not shrink the weights.** Every CP rank holds the full model, unless FSDP shards it.
- **The backward of the ring is communication again.** A hang in `loss.backward()` usually means the ranks did not run the same attention calls.

---

## In practice

### When to use it

My reading, not a rule from the docs:

1. If a sample fits on one GPU, do not use CP. FSDP splits the batch with far less communication.
2. If it does not fit, first try [mixed precision](../../02-training-techniques/01-mixed-precision.md) and [activation checkpointing](../../02-training-techniques/04-activation-checkpointing/intro.md): they cost no communication.
3. If one sample still does not fit, CP is the method that splits it.

CP sends every key and value across the link in every attention layer, so its ranks should share a fast link. Keep the CP group inside one machine where possible, and put the data-parallel dim across machines.

### TorchTitan

[TorchTitan](https://github.com/pytorch/torchtitan), PyTorch's reference codebase for large-model training, has context parallelism as one of its mesh dims. This is from reading its source in December 2026, not from running it:

- **Configuration.** `parallelism.context_parallel_degree` sets the size of the `cp` mesh dim. The world size is `dp_replicate x dp_shard x cp x tp x pp`.
- **It does not go through the `context_parallel(...)` context manager.** Each attention module has context-parallel variants of its own, and a config transform (`ContextParallelTransform`) swaps them in. The communication is ordinary model code, not a patched function.
- **Two families of variants.**
  - *All-gather K/V*: the queries stay sharded, keys and values are all-gathered, and the backward is a reduce-scatter. This is the [all-gather](./01-how-it-works.md#all-gather) scheme of these notes.
  - *Ulysses*: an all-to-all changes the sharding **from tokens to heads**. Afterwards every rank holds the full sequence, but only for its share of the attention heads. It runs normal attention and a second all-to-all changes the sharding back. This needs the number of heads to be divisible by the CP degree (times the TP degree), and uses no load balancer.
- **Load balancing is optional and off by default** (`context_parallel_load_balancer`). The available balancers reuse PyTorch's private ones: head-tail, and one for FlexAttention block masks.
