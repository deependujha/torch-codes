# Torch Codes

Helpful codes and to-the-point notes for PyTorch and Lightning.

## Sections

| Section | Pages |
|---|---|
| [Concepts](./01-concepts/intro.md) | [Module vs Parameter vs Buffer](./01-concepts/01-module-parameter-buffer.md), [train vs eval vs no_grad vs inference_mode](./01-concepts/02-train-eval-no-grad-inference-mode.md), [Hooks, Backward Pass & retain_graph](./01-concepts/03-hooks.md), [Core Autograd](./01-concepts/04-core-autograd.md), [Dataset & DataLoader](./01-concepts/05-dataset-and-dataloader.md) |
| [Training Techniques](./02-training-techniques/intro.md) | [Mixed Precision (AMP)](./02-training-techniques/01-mixed-precision.md), [Gradient Clipping](./02-training-techniques/02-gradient-clipping.md), [LR Schedulers](./02-training-techniques/03-lr-schedulers.md), [Activation Checkpointing](./02-training-techniques/04-activation-checkpointing/intro.md), [Gradient Accumulation](./02-training-techniques/05-gradient-accumulation.md) |
| [Distributed Training](./03-distributed-training/intro.md) | [Communication Primitives](./03-distributed-training/01-communication-primitives.md), [DeviceMesh & DTensor](./03-distributed-training/02-device-mesh-and-dtensor.md), [DDP](./03-distributed-training/03-ddp/intro.md), [FSDP1 (`FullyShardedDataParallel`)](./03-distributed-training/04-fsdp1/intro.md), [FSDP2 (`fully_shard`)](./03-distributed-training/05-fsdp2/intro.md), [Tensor Parallelism](./03-distributed-training/06-tensor-parallelism/intro.md), [Sequence Parallelism](./03-distributed-training/07-sequence-parallelism/intro.md), [Context Parallelism](./03-distributed-training/08-context-parallelism/intro.md), [Pipeline Parallelism](./03-distributed-training/09-pipeline-parallelism/intro.md), [Expert Parallelism](./03-distributed-training/10-expert-parallelism/intro.md) |

Each section's first page lists its pages.
