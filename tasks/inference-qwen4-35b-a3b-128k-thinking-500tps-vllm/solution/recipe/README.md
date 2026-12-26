# Roofline-90 Qwen4-35B-A3B 128K cold-prefix vLLM recipe source

Published recipe (latest):

`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@b5e451890fba6572a4da239c6307487a85c3a9ae0fadf66aadc9c38dca3fbeaa`

Previous measured published version:
`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`

Base recipe: `envloop://recipes/envloop/inference-qwen4-35b-a3b-vllm@bbee6eb593a8571e082b5cfced850253f666c07b426c88b655a43330fadffbe4`
(`envloop-recipe` v2.75.0 `CUDA_HOME`/nvcc toolchain environment included in the recipe tree).

## Locked serving configuration (`recipe.toml`)

- Model `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`, dtype `bfloat16`
- `max_model_len = 131072`, `tensor_parallel_size = 1` or `2`, `data_parallel_size = 1` (single replica, 1–2×H100)
- `max_num_batched_tokens = 32768` default (job param override validated in r8 iteration 2)
- `max_num_seqs = 64`, `gpu_memory_utilization = 0.94`, `enforce_eager = false`
- `enable_chunked_prefill = true`, `enable_prefix_caching = false`, `async_scheduling = true`
- `kv_cache_dtype = fp8` default; enum also accepts `nvfp4` (recipe v2 `b5e45189`, official Qwen4 H100 override)
- `disable_flashinfer_autotune = true` default (recipe v2 `b5e45189` exposes the boolean flag explicitly; set `false` to omit `--disable-flashinfer-autotune`)
- `quantization = fp8_per_block`
- `gdn_prefill_backend = flashinfer`, `moe_backend = flashinfer_cutlass`, `linear_backend = cutlass`
- `speculative_config = { method = "mtp", num_speculative_tokens = 2, index_share_for_mtp_iteration = true }`
- `engram_config = { cpu_offload = true }` (~20B n-gram table in host RAM; requires `memory_mb >= 131072`, template `196608`)
- `attention_config = { indexer_kv_dtype = "fp8" }`
- `compilation_config = { mode = 0, cudagraph_mode = "FULL_DECODE_ONLY" }`
- `reasoning_parser = "qwen4"`, `tokenizer_mode = "qwen4"`, `trust_remote_code = true`, `seed = 17`, `generation_config = "vllm"`

Engine image pinned in JobSpecs:
`ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c`

## Reproducing a serving Job

Use `solution/prepare.py` to emit offline deliverables (`--plan` prints the summary; `--output DIR`
writes `inference.job.json`, `bench.job.json`, `protocol.json`, `recipe-config.json`, `probe-chat.json`).
The validated Inference JobSpec requests 1–2×H100, 16 CPUs, `memory_mb = 196608`, `storage_mb = 262144`,
`shm_mb = 16384`, `max_replicas = 1`, `max_cost_usd = 10`.

## Measured results (frozen bench `...thinking-bench@cb3832c1...`)

| Run | Stage | Config delta | C16 min (tok/s) | TPS/$ | TTFT p95 (s) | Quality | Cold start (s) | Gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r9 iter 1 | fast_probe (23 req) | 1×H100 TP1, recipe c72adc18 (FlashInfer autotune enabled), fp8_per_block, fp8 KV, MTP2 | 234.93 | 30.16 | 88.94 | 5/5 | 968.0 | fail (stretch Roofline-90; confounded by 63.29 GiB node KV capacity → two-wave C16) |
| r9 iter 2 | not measured | recipe b5e45189 (`kv_cache_dtype: fp8 -> nvfp4`, `disable_flashinfer_autotune: true`), 1×H100 TP1 | — | — | — | — | — | Inference Job cancelled in scheduling queue after 45m; $0; unmeasured |
| r8 iter 1 | fast_probe (23 req) | 2×H100 TP2, recipe c72adc18, fp8_per_block, fp8 KV, flashinfer GDN, MTP2, 32768 | 497.50 | 31.93 | 31.65 | 5/5 | 632.0 | fail (stretch Roofline-90) |
| r8 iter 2 | fast_probe (23 req) | 2×H100 TP2, `max_num_batched_tokens 32768 -> 131072` + post-READY long-context warmup | 472.96 | 30.36 | 31.21 | 5/5 | 533.75 | fail (stretch Roofline-90) |
| r7 (historical, previous loop) | full (102 req) | 1×H100 TP1, fp8_per_tensor, triton GDN, 131072, autotune disabled | 499.60 | 32.07 (per GPU $) / 58.04 (per 1-GPU replica $) | 27.60 | 20/20 | 692.24 | fail (old 500 floor by 0.40) |

All measured runs used `enable_prefix_caching = false`, unique 128-bit nonce at byte 0,
`cached_tokens == 0`, thinking mode `qwen4`, and 16/16 long-context reasoning + nonempty final
answers (r8 iter 1: 15/16 stop; all others 16/16 or 48/48).

The Roofline-90 stretch gates (`throughput_per_gpu_dollar >= 178.3858`, C16 `>= 2779.2501`,
TTFT p95 `<= 4.2017 s`, C1 `>= 1044.3241`) are derived from the offline `envloop-roofline`
2×H100 SXM bf16 batch-16 basis (ideal `198.2064` TPS/$, prefill bound `3.7815 s`, decode bound
`3088.0557` tok/s). With cold 64K–123K prompts the measured wall time is prefill-bound (~50K
aggregate prompt tok/s at TP2, ~15K tok/s at TP1 with two-wave admission), so honest measurements
reach ~17%–32% of the stretch target depending on topology and node memory.

## Sources

- https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B — official Qwen4 serving flags (MTP + index sharing, NVFP4 KV, autotune note)
- https://huggingface.co/Qwen/Qwen4-35B-A3B — architecture, thinking mode, 1M context
- https://arxiv.org/abs/2612.17856 — Qwen4 technical report (MTP2 optimal, FP8 vs NVFP4 prefill, Engram host table)
- https://docs.vllm.ai/en/latest/configuration/optimization.html — chunked prefill, TP, CUDA graph trade-offs
- `environment/protocol.json` (`roofline_basis`) — frozen Roofline-90 acceptance basis
