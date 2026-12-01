# Research bibliography and pinned references

Primary papers, author reports, source repositories and official documentation used by
LiLLM. Every entry was resolved to an exact revision on **2026-11-30** (arXiv version
numbers come from the arXiv API; commit hashes from the GitHub API; crate versions from
the crates.io sparse index and `Cargo.lock`). These are references, not proof that LiLLM
reproduces any result. "Implementation" names the LiLLM module and the validating tests
that realise the reference (see `docs/implementation-status.md` for test evidence).

| ID | Reference (pinned revision, date checked 2026-11-30) | LiLLM decision and limits | Implementation |
|---|---|---|---|
| R01 | Microsoft AI, [Frontier Pre-training at Microsoft AI (MAI Base 2)](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/) (web page, checked 2026-11-30) | Informs the joint learning-rate / effective-decay search and activation-gradient diagnostics; distributed MoE numerical settings are not transferable to one RTX 3090. | `lillm-train` LR/WD grid config, `experiments/` plans |
| R02 | Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982v1) (v1, 2025-02-24); [Moonlight implementation](https://github.com/MoonshotAI/Moonlight) commit `c2ad5b20c605086526a179d36901bfc41b52b44b` | Matrix shape-aware scaling `sqrt(max(1, rows/cols))` and decoupled decay; compared in local joules, not adopted as a winner. | `lillm-train` Muon reference |
| R03 | Karpathy, [nanochat](https://github.com/karpathy/nanochat) commit `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` (2026-07-03): [model](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py), [optimiser](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py), [experiment log](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LOG.md) | Modern dense reference (ReLU², QK-Norm, hybrid optimiser). The Python framework is not reproduced; hyperparameters are hypotheses, not constants. | `lillm-core` dense family, `lillm-train` optimisers |
| R04 | Yang et al., [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388v1) (v1, 2025-05-14) | GQA, QK-Norm, RoPE (split-half layout), RMSNorm, SwiGLU for the interoperability profile; no claim of an actual Qwen model. | `lillm-core` `qwen-compatible` family |
| R05 | Yang, Kautz, Hatamizadeh, [Gated Delta Networks](https://arxiv.org/abs/2412.06464v3) (v3, 2025-03-06) | Optional hybrid token mixer; **not implemented** (explicitly unsupported); specialised kernels and long-context gains are not assumed on Ampere. | — |
| R06 | Eldan, Li, [TinyStories](https://arxiv.org/abs/2305.07759v2) (v2, 2023-05-24) | Restricted corpus for small models; all parameters are counted; coherence is not guaranteed. | dataset import, evaluation |
| R07 | [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (last modified 2024-08-12), licence `cdla-sharing-1.0`; files `TinyStories-train.txt` (1,924,281,556 B), `TinyStories-valid.txt` (19,447,282 B, SHA-256 `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`), `TinyStoriesV2-GPT4-train.txt`, `TinyStoriesV2-GPT4-valid.txt`, Parquet shards under `data/`; stories separated by the end-of-text marker | Pinned by commit, never by mutable `main`; upstream licence reviewed (CDLA-Sharing-1.0); not redistributed in Git. | `lillm-data` dataset acquisition |
| R08 | Hu et al., [MiniCPM](https://arxiv.org/abs/2404.06395v3) (v3, 2024-06-03) | Warmup-Stable-Decay scheduling; scale constants are not copied. | `lillm-train` scheduler |
| R09 | Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556v1) (v1, 2022-03-29) | Compute-constrained comparison mindset; coefficients are not extrapolated. | experiment design |
| R10 | Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290v3) (v3, 2024-07-29) | DPO loss with frozen reference policy. | `lillm-train` DPO |
| R11 | Hu et al., [LoRA](https://arxiv.org/abs/2106.09685v2) (v2, 2021-10-16) | Frozen base, low-rank update `(α/r)BA`, merge parity. | `lillm-train` LoRA |
| R12 | Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300v3) (v3, 2024-04-27), GRPO section | Group-relative advantage and clipped ratio; only tiny verifiable tasks. | `lillm-train` GRPO |
| R13 | Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531v1) (v1, 2015-03-09) | Temperature-scaled soft targets. | `lillm-train` distillation |
| R14 | OpenAI, [Parameter Golf](https://github.com/openai/parameter-golf) commit `f5c079314c4877fbb0af378c0abade5a8ca33d3a` (2026-05-04) | Recurrence and quantisation inspiration; artefact size is not electricity efficiency. | experiment ideas only |
| R15 | Akhtar et al., [When Does Muon Actually Win?](https://arxiv.org/abs/2610.21555v1) (v1, 2026-10-15); Mehta et al., [Muon: Training and Trade-offs with Latent Attention and MoE](https://arxiv.org/abs/2509.24406v1) (v1, 2025-09-29) | Small/medium-model optimiser data versus wall-time trade-offs; motivates measuring joules per validated loss, not assuming Muon wins. | Muon/AdamW comparison plans |
| R16 | Adito, [Training a Language Model End-to-End in Rust: An Experience Report](https://arxiv.org/abs/2609.25008v1) (v1, 2026-07-27) | Framework risks (silent gradient/performance defects); treated as risks to test, not as present defects of Burn 0.22.1. | `framework-qualification.md` |
| R17 | [Burn documentation](https://burn.dev/docs/burn/); [Burn source](https://github.com/tracel-ai/burn) tag `v0.22.1` = commit `907ab111a02c2dea47bc41633754f095c6b2220e` (2026-10-20) | Tensor primitives, autodiff, optimiser parity references, burnpack records. Exact API recorded in `burn-0.22-api-notes.md`. | all ML crates |
| R18 | [CubeCL](https://github.com/tracel-ai/cubecl) tag `v0.11.4` = commit `d092bd99b1323d58c3c58c042da237b46bb17dfd` (2026-11-09); [NVIDIA Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/) | GPU backend behind Burn's CUDA device; Ampere has no FP8 tensor cores; CUDA path is selectable, not required for CPU builds. | `cuda` cargo feature |
| R19 | [NVIDIA NVML API reference](https://docs.nvidia.com/deploy/nvml-api/); [`nvml-wrapper`](https://docs.rs/nvml-wrapper/) 0.13.0 | GPU-board telemetry and capability probe; never a wall-energy measurement. | `lillm-telemetry` NVML probe |
| R20 | [SafeTensors](https://github.com/safetensors/safetensors) (Rust crate 0.8.0) | Portable tensor-only weights in the canonical bundle; no execution graph. | `lillm-inference` bundle |
| R21 | [SvelteKit adapters](https://svelte.dev/docs/kit/adapters), `adapter-static` | Static GUI served by Axum. | `frontend/` |
| R22 | [Effect](https://github.com/Effect-TS/effect) and [Effect Schema v4](https://effect.website/docs/v4/schema/introduction) / [v3](https://effect.website/docs/v3/schema/introduction) | Typed services and runtime validation of untrusted API/SSE payloads. The qualified version is recorded in `frontend/package.json`; APIs of different majors are never mixed. | `frontend/src/lib/effects`, `frontend/src/lib/schema` |
| R23 | [Apache ECharts](https://echarts.apache.org/en/index.html) | Charts, heatmaps, scatter; thin Svelte wrapper with disposal. | `frontend/src/lib/components/charts` |
| R24 | [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) tag `v0.23.2` = commit `88a4498ad4ea1a9487b0a9b0ff881383fd5a06a3` (2026-09-03), Rust crate 0.23.2 | Independent reference for byte-level BPE parity and `tokenizer.json` compatibility. | `lillm-data` tokenizer tests |
| R25 | [Axum](https://github.com/tokio-rs/axum) 0.8.9, [OpenAPI](https://spec.openapis.org/oas/latest.html) via `utoipa` 6.0.0, [TailwindCSS](https://tailwindcss.com/docs) | Control plane, typed contract, UI styling. | `lillm-server`, `frontend/` |
| R26 | Su et al., [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864v5) (v5, 2023-11-08) | RoPE mathematics; both adjacent-pair and split-half layouts implemented explicitly. | `lillm-core` rope |
| R27 | Zhang, Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467v1) (v1, 2019-10-16) | RMSNorm with FP32 reduction. | `lillm-core` rms_norm |
| R28 | Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245v3) (v3, 2023-12-23); Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7) (v7, 2023-08-02) | Head sharing and scaled dot-product attention. | `lillm-core` attention |
| R29 | Loshchilov, Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101v3) (v3, 2019-01-04) | AdamW baseline and the LR × decay relation. | `lillm-train` AdamW |
| R30 | [SQLite WAL](https://sqlite.org/wal.html), [JSON Lines](https://jsonlines.org/), [Apache Parquet](https://parquet.apache.org/docs/) | Storage access patterns; derived typed Parquet snapshots with no dual write. | `lillm-telemetry`, `lillm-registry` |
| R31 | Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909v5) (v5, 2016-06-10); [GPT-2 report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | BPE and byte-level context; LiLLM's merge and tie-break rules are its own and documented. | `lillm-data` BPE |
| R32 | Karpathy, [micrograd](https://github.com/karpathy/micrograd) commit `7bc720e951fe422b8f8814aa5aa1b64121d26b4c` (2026-08-03) | Scalar reverse-mode learning exercise (not a tensor framework). | `lillm-core` autodiff |
| R33 | Jordan, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) | Newton–Schulz coefficients `(3.4445, -4.7750, 2.0315)`, 5 iterations, Nesterov momentum; variant semantics reconciled explicitly. | `lillm-train` Muon reference |
| R34 | Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202v1) (v1, 2020-02-12) | SwiGLU architecture comparison. | `lillm-core` MLP |
| R35 | Dehghani et al., [Universal Transformers](https://arxiv.org/abs/1807.03819v3) (v3, 2019-03-05) | Foundational depth recurrence; adaptive halting is optional and not implemented. | loop family background |
| R36 | Geiping et al., [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn)](https://arxiv.org/abs/2502.05171v2) (v2, 2025-02-17) | Prelude/core/coda inspiration and variable inference compute; billion-scale results are not transferable. | `lillm-core` loop family |
| R37 | Zhu et al., [Scaling Latent Reasoning via Looped Language Models (Ouro)](https://arxiv.org/abs/2510.25741v6) (v6, 2026-10-11) | Learned depth allocation as research reference; mandatory halting is not adopted. | background only |
| R38 | Schwethelm et al., [How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](https://arxiv.org/abs/2604.21106v4) (v4, 2026-10-28) | Distinguishes unique depth and repeated computation; no universal recurrence-equivalence factor assumed. | matched comparison plans |
| R39 | Marchenko et al., [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/abs/2610.00673v2) (v2, 2026-11-23) | Controlled recipes and input mixing; their budgets dwarf LiLLM's. | injection ablation plan |
| R40 | Huang et al., [Towards Looped Models Done Right, Part I](https://arxiv.org/abs/2610.23036v1) (v1, 2026-10-16) | Sandwich topology and reinjection ablations; empirical claims limited to studied scales. | `lillm-core` loop family |
| R41 | [Burn Book: ONNX import/export](https://burn.dev/books/burn/onnx-import.html), [ONNX specification](https://onnx.ai/onnx/); `burn-onnx` 0.22.0 (the release compatible with Burn 0.22.x, not the matching number) | Experimental graph capture evaluated as a candidate; explicit standard-operator graph builder is the validated path. | `lillm-inference` ONNX export |
| R42 | [ONNX Runtime](https://onnxruntime.ai/) 1.27.1 (nixpkgs) via [`ort`](https://docs.rs/ort/) 2.0.0-rc.15 (`load-dynamic`) | Independent CPU graph execution and parity. | `lillm-inference` ONNX validation |
| R43 | [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [llama.cpp model architecture guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md) | Metadata, tensor layouts and runtime architecture compatibility. | `lillm-inference` GGUF writer |
| R44 | [Qwen3 source](https://github.com/QwenLM/Qwen3) commit `7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e` (2026-01-09), [Qwen3 llama.cpp guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/run_locally/llama.cpp.md) | Pinned dense runtime contract (QK-Norm, split-half RoPE, SwiGLU, epsilon 1e-6, rope base 1e6); no pretrained weights are downloaded. | `lillm-core` `qwen-compatible`, GGUF export |
| R45 | [llama.cpp](https://github.com/ggml-org/llama.cpp) commit `4e97ac86ebe2c4cb8212d98d2641ad6768810896` (build 10666, 2026-08-28; the nixpkgs `llama-cpp` package used as the CPU validator) | Independent GGUF runtime and quantiser (`llama-cli`, `llama-perplexity`, `llama-quantize`) with `-ngl 0`. | `lillm-inference` GGUF validation |
| R46 | [Apache Arrow Rust](https://github.com/apache/arrow-rs) 60.2.0 (`arrow`, `parquet`), [DuckDB Parquet documentation](https://duckdb.org/docs/stable/data/parquet/overview) | Typed Parquet writer and independent analytical consumer; not a second canonical source. | `lillm-telemetry` Parquet export |

## Reading order

TinyStories (R06/R07), nanochat (R03), Qwen3 (R04) and the Rust experience report (R16)
first; then MAI (R01), Muon (R02, R15, R33) and MiniCPM (R08) before designing
experiments; the looped-model papers (R35–R40) before the recurrence comparisons.
Frontier results and artefact-size competitions do not establish energy-optimal settings
for a single RTX 3090.

## Additional pins

- Rust toolchain 1.99.1 (`rust-toolchain.toml`); Nix inputs in `flake.lock`.
- Bun and frontend packages in `frontend/package.json` / `bun.lock`.
- Dataset licence: CDLA-Sharing-1.0 (upstream card); redistribution conditions must be
  checked before sharing derived shards or tokenizers.
