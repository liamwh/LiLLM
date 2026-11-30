# ADR-023: Post-training

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Demonstrate the full lifecycle, without promising gains from every method.

## Decision

Cover full SFT, LoRA SFT, DPO and GRPO from comparable checkpoints, plus teacher/student distillation using LiLLM models and common tokenizer. Use local verifiable story rewards. SimPO optional; PPO deferred.

## Alternatives considered

Sequentially applying every method confounds attribution; paid API teachers/judges add costs and are unnecessary.

## Consequences and trade-offs

DPO needs a frozen reference; GRPO needs logged rollout policy, reward and zero-variance handling. Distillation adds teacher compute. Required educational coverage is subject to energy gate; report unrun experiments.

## Validation / evidence still needed

Check response masks, LoRA freeze, preference loss signs, GRPO reward hacking and student KL; compare against unchanged SFT and held-out prompts.

## References

- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)
- [Shao et al., DeepSeekMath](https://arxiv.org/abs/2402.03300)
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
