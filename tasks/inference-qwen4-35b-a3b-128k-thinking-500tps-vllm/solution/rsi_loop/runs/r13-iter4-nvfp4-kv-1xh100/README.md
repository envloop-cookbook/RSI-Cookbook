# r13 Iteration 4 — r13-iter4-nvfp4-kv-1xh100

- **Loop**: `qwen4-35b-a3b-128k-roofline90-r13` · **Target layer**: `layer_inference_serving` · **Primary metric**: `throughput_per_gpu_dollar`
- **Decision**: `reject` · **Hardware**: 1× H100 80GB TP1×DP1 (contingency; frozen target 2×H100_SXM)
- **Recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@595ea56fad1f6fb61b643cd546d03daf587a9ae421f7b56e8e06e0a076f00d06` (commit `b9d73afd3610aeba2124ac8c9bb6954e5e7b914f`)

## Parameter & Optimization Diff

| Parameter / Change |
| --- |
| `kv_cache_dtype: fp8 -> nvfp4 (official Qwen4 Hopper hardware override; target QSA KV reads/capacity)` |
| `attention_config.indexer_kv_dtype: fp8 -> fp8 (unchanged; paired official indexer setting)` |
| `max_num_batched_tokens: 8192 -> 32768 (revert iteration 3 to iteration 1 baseline)` |
| `compilation_config.cudagraph_mode: FULL_AND_PIECEWISE -> FULL_DECODE_ONLY (revert iteration 3)` |
| `compilation_config.max_prefill_cudagraph_capture_tokens: 8192 -> unset (revert iteration 3)` |
| `compilation_config.mode: 0 -> 0 (unchanged; Qwen4 breakable-CUDA-graph path forces mode NONE)` |
| `moe_backend: flashinfer_cutlass -> flashinfer_cutlass (unchanged; revert iteration 2 MegaMoE MXFP4)` |
| `enable_expert_parallel: false -> false (unchanged)` |
| `quantization_config.moe: unset -> unset (unchanged)` |
| `engram_config.cpu_offload: true -> true (unchanged)` |
| `speculative_config.num_speculative_tokens: 2 -> 2 (unchanged; MTP-2)` |
| `max_num_seqs: 64 -> 64 (unchanged)` |
| `gpu_memory_utilization: 0.94 -> 0.94 (unchanged)` |
| `enable_prefix_caching: false -> false (unchanged; cold-prefix protocol)` |
| `enable_profiler: true -> false (observation-only off vs iter1 profile run)` |

## Measured Results (frozen fast_probe, 23 requests)

| Metric | Value |
| --- | ---: |
| `throughput_per_gpu_dollar` | **35.8461 TPS/($/hr)** |
| `aggregate_output_tps_c16_min` | 279.2409 tok/s |
| `c16_wall_sec` | [75.99531364440918] |
| `ttft_p95_sec` | 62.1924 s |
| `quality_dev` | 5/5 (pass_rate 1.0) |
| `long_context` | 16/16 answer_ok, 16/16 finish_stop, 16/16 reasoning, 16/16 nonempty |
| `cached_tokens` / unreported | 0 / 21; unique nonces True, unique prompt sha256 True |
| `cold_start_ready_sec` | 565.85 s (gate <= 1200) |

## Jobs, Spend & Cleanup

- Inference job: `job_01MAYNXQGCBJNQTC2WHBQFR8S9` — cancelled, `service_status=DELETED`, cleanup confirmed, replicas active 0 / ready 0; cost $1.972235.
- Bench job: `job_01MAYPJ1ZB6JSJP9GNJ9TFG6G9` — completed; cost $0.021867.
- Iteration total: **$1.994102**; loop cumulative: **$14.846853** of $20.00.
- Audit verdict / caveats: see the loop report and iteration audit; 1×H100 measurements are not a 2×H100 pass, and only Stage 1 fast_probe was run.

## Files

- `report.json` — sanitized machine-readable run report
- `benchmark-summary.json` — raw frozen bench evaluation summary
- `monitor-summary.json` — platform `/monitor/metrics` summary (request_metrics_available=false; see report caveats)
- `inference.job.json`, `bench.job.json` — sanitized job request specs
- `recipe-config.json`, `probe-chat.json`, `protocol.json` — configuration/probe/protocol snapshots

## Change log

Hypothesis: Isolate the official Qwen4 Hopper KV-cache format override on top of the iteration 1 baseline: kv_cache_dtype: fp8 -> nvfp4 (attention_config.indexer_kv_dtype staying fp8), while reverting iteration 3's coupled changes and iteration 2's MegaMoE: max_num_batched_tokens: 8192 -> 32768; compilation_config.cudagraph_mode: FULL_AND_PIECEWISE -> FULL_DECODE_ONLY; compilation_config.max_prefill_cudagraph_capture_tokens: 8192 -> unset; moe_backend flashinfer_cutlass, enable_expert_parallel false, quantization_config.moe unset unchanged. Target: reduce KV-read time in the profiled Full Attention/QSA hotspot (25.77% of C16 prefill GPU kernel) and increase KV capacity at 128K long context. Other baseline params unchanged: gpus 1, tp1, dp1, max_num_seqs 64, gpu_memory_utilization 0.94, enable_prefix_caching false, enable_chunked_prefill true, async_scheduling true, linear_backend cutlass, MTP-2, engram_config.cpu_offload true, compilation_config.mode 0, enable_profiler false.
