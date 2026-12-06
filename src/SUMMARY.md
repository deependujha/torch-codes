# Summary

[Introduction](./intro.md)

- [Concepts](./01-concepts/intro.md)
   - [Module vs Parameter vs Buffer](./01-concepts/01-module-parameter-buffer.md)
   - [train vs eval vs no_grad vs inference_mode](./01-concepts/02-train-eval-no-grad-inference-mode.md)
   - [Hooks, Backward Pass & retain_graph](./01-concepts/03-hooks.md)
   - [Core Autograd](./01-concepts/04-core-autograd.md)
- [Training Techniques](./02-training-techniques/intro.md)
   - [Mixed Precision (AMP)](./02-training-techniques/01-mixed-precision.md)
   - [Gradient Clipping](./02-training-techniques/02-gradient-clipping.md)
   - [LR Schedulers](./02-training-techniques/03-lr-schedulers.md)
   - [Activation Checkpointing](./02-training-techniques/04-activation-checkpointing/intro.md)
      - [How It Works](./02-training-techniques/04-activation-checkpointing/01-how-it-works.md)
      - [API & Usage](./02-training-techniques/04-activation-checkpointing/02-api-and-usage.md)
      - [Selective Checkpointing & Offload](./02-training-techniques/04-activation-checkpointing/03-selective-checkpointing-and-offload.md)
   - [Gradient Accumulation](./02-training-techniques/05-gradient-accumulation.md)
