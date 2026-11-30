# ADR-011: Model family

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

We need a modern, small dense model rather than reproducing frontier infrastructure.

## Decision

Use a decoder-only transformer inspired by nanochat and Qwen3. Gated DeltaNet hybrid and depth recurrence are optional experiments after baseline; defer MoE and Mamba-2.

## Alternatives considered

GPT-2 or Llama as conceptual baselines; recurrent/linear attention has benefits at longer sequences but specialised kernel costs.

## Consequences and trade-offs

Novel architecture is not automatically more energy-efficient on Ampere. Keep reference code readable and modular.

## Validation / evidence still needed

Establish dense baseline; only introduce alternatives with controlled energy-matched experiments.

## References

- [Karpathy, nanochat source](https://github.com/karpathy/nanochat)
- [nanochat model implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Yang et al., Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [OpenAI, Parameter Golf](https://github.com/openai/parameter-golf)
