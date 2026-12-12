# FSDP1 (`FullyShardedDataParallel`)

The first implementation of fully sharded data parallel in PyTorch: a **wrapper class** around the model. The idea is the same as in [FSDP2](../05-fsdp2/intro.md): every GPU stores only its piece of the weights, gradients and optimizer state, and gathers a block's full weights just before the block runs. The mechanics differ. FSDP1 flattens the parameters of each wrapped module, joins them into one long 1D parameter, and cuts **that** into pieces.

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

model = FSDP(model, auto_wrap_policy=ModuleWrapPolicy({Block}))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # after wrapping
```

> [!NOTE]
> Write new code with [FSDP2](../05-fsdp2/intro.md). The PyTorch documentation tells FSDP1 users to "consider migrating to FSDP2". This topic is for reading and running code that still uses FSDP1, and for moving it over.

Read [FSDP2: How It Works](../05-fsdp2/01-how-it-works.md) first. The reason for sharding and the life of one training step are explained there and not repeated here.

- [How It Works](./01-how-it-works.md): the wrapper, the flat parameter, what a rank really stores, and the sharding strategies.
- [Usage](./02-usage.md): wrapping, the training loop, gradient clipping, mixed precision, `no_sync`, state dicts and checkpoints. The parts worth knowing for reading existing code:
  - [Wrapping](./02-usage.md#wrapping): what becomes a unit.
    - [The order: inner first, root last](./02-usage.md#the-order-inner-first-root-last): the same rule as FSDP2.
    - [`auto_wrap_policy`](./02-usage.md#auto_wrap_policy): `ModuleWrapPolicy`, `transformer_auto_wrap_policy`, `size_based_auto_wrap_policy`, `CustomPolicy`, your own callable.
    - [`wrap` and `enable_wrap`](./02-usage.md#wrap-and-enable_wrap): marking layers inside the model's code.
    - [Rules](./02-usage.md#rules) and [constructor arguments](./02-usage.md#constructor-arguments)
  - [`use_orig_params`](./02-usage.md#use_orig_params): what `named_parameters()` shows with `False` and `True`, and why the optimizer cares.
  - [Lightning](./02-usage.md#lightning): what `FSDPStrategy` does step by step, its arguments next to plain PyTorch, `configure_model`, checkpoints.
- [FSDP1 vs FSDP2](./03-fsdp1-vs-fsdp2.md): what changed and why, in detail:
  - [Flat parameter against per-parameter sharding](./03-fsdp1-vs-fsdp2.md#flat-parameter-against-per-parameter-sharding): what each means, on the same four tensors.
  - [State dicts: why FSDP2 needs no communication](./03-fsdp1-vs-fsdp2.md#state-dicts-why-fsdp2-needs-no-communication)
  - [GPU memory: `record_stream` and the rate limiter](./03-fsdp1-vs-fsdp2.md#gpu-memory-record_stream-and-the-rate-limiter)
  - [The API: a wrapper against in place](./03-fsdp1-vs-fsdp2.md#the-api-a-wrapper-against-in-place)
  - [Control over communication](./03-fsdp1-vs-fsdp2.md#control-over-communication)
  - [What FSDP2 gives up](./03-fsdp1-vs-fsdp2.md#what-fsdp2-gives-up)
  - [In a few sentences](./03-fsdp1-vs-fsdp2.md#in-a-few-sentences): the answer to "how is FSDP2 different".
  - then the argument-by-argument mapping, a checkpoint moved from one to the other, and measured numbers side by side.
