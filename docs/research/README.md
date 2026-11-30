# Research bibliography

Primary papers, author reports, source repositories and official documentation used to inform the approved ADRs. Links checked on 2026-11-30. These are references, not proof that LiLLM will reproduce the results. Before implementation, pin source commits, paper revisions and library versions.

- **MAI:** [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- **Muon:** [Liu et al., Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- **MuonSmall:** [Akhtar et al., When Does Muon Actually Win?](https://arxiv.org/abs/2610.21555)
- **NanoChat:** [Karpathy, nanochat source](https://github.com/karpathy/nanochat)
- **NanoGPT:** [nanochat model implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py)
- **NanoOpt:** [nanochat optimiser implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py)
- **Qwen:** [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- **Delta:** [Yang et al., Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- **MiniCPM:** [Hu et al., MiniCPM](https://arxiv.org/abs/2404.06395)
- **TinyStories:** [Eldan and Li, TinyStories](https://arxiv.org/abs/2305.07759)
- **TinyData:** [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- **Chinchilla:** [Hoffmann et al., Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- **Golf:** [OpenAI, Parameter Golf](https://github.com/openai/parameter-golf)
- **DPO:** [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- **LoRA:** [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)
- **GRPO:** [Shao et al., DeepSeekMath](https://arxiv.org/abs/2402.03300)
- **Distill:** [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- **RustLM:** [Adito, Training a Language Model End-to-End in Rust: An Experience Report](https://arxiv.org/abs/2609.25008)
- **Burn:** [Burn API documentation](https://burn.dev/docs/burn/)
- **NVML:** [NVIDIA NVML API reference](https://docs.nvidia.com/deploy/nvml-api/)
- **SafeTensors:** [SafeTensors format and source](https://github.com/safetensors/safetensors)
- **Svelte:** [SvelteKit adapters](https://svelte.dev/docs/kit/adapters)
- **Effect:** [Effect source and documentation](https://github.com/Effect-TS/effect)
- **Schema:** [Effect Schema introduction (v4 documentation; version to be qualified)](https://effect.website/docs/v4/schema/introduction)
- **ECharts:** [Apache ECharts](https://echarts.apache.org/en/index.html)
- **Tokenizers:** [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)

## Reading order

Start with TinyStories, nanochat, Qwen3 and the Rust training experience report. Then read MAI, Muon, the small-model Muon comparison and MiniCPM before designing experiments. Chinchilla and Parameter Golf inform efficiency; post-training references are relevant after a valid base checkpoint. Frontier results and artefact-size competitions do not establish energy-optimal settings for a 3090.
