# r13 Iteration 1 — r13-iter1-profile-1xh100-fp8

- **Loop**: `qwen4-35b-a3b-128k-roofline90-r13` · **Target layer**: `layer_inference_serving` · **Primary metric**: `throughput_per_gpu_dollar`
- **Decision**: `inconclusive` · **Hardware**: 1× H100 80GB TP1×DP1 (contingency; frozen target 2×H100_SXM)
- **Recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@8b32cd6fee64d37181df4389a99aac6202e333d52d3b775f63f4fa775e5c44b8` (commit `4e3f3d7b14a7cbb75cecb511c4e8c31cb3bf86ac`)

## Parameter & Optimization Diff

| Parameter / Change |
| --- |
| `enable_profiler: false -> true (observability-only recipe 8b32; engine args identical to baseline c72adc18)` |
| `gpus: 2 -> 1 (1x H100 contingency; 2x placements failed before READY)` |
| `tensor_parallel_size: 2 -> 1; data_parallel_size: 1 -> 1 (1x H100 TP1xDP1 contingency)` |
| `max_num_batched_tokens: 32768 -> 32768 (unchanged)` |
| `max_num_seqs: 64 -> 64 (unchanged)` |
| `gpu_memory_utilization: 0.94 -> 0.94 (unchanged)` |
| `kv_cache_dtype: fp8 -> fp8 (unchanged)` |
| `engram_config.cpu_offload: true -> true (unchanged)` |
| `speculative_config.num_speculative_tokens: 2 -> 2 (unchanged)` |
| `compilation_config.mode: 0 -> 0 (unchanged)` |
| `compilation_config.cudagraph_mode: FULL_DECODE_ONLY -> FULL_DECODE_ONLY (unchanged)` |

## Measured Results (frozen fast_probe, 23 requests)

| Metric | Value |
| --- | ---: |
| `throughput_per_gpu_dollar` | **61.1168 TPS/($/hr)** |
| `aggregate_output_tps_c16_min` | 476.1001 tok/s |
| `c16_wall_sec` | [48.70404624938965] |
| `ttft_p95_sec` | 38.6510 s |
| `quality_dev` | 5/5 (pass_rate 1.0) |
| `long_context` | 16/16 answer_ok, 16/16 finish_stop, 16/16 reasoning, 16/16 nonempty |
| `cached_tokens` / unreported | 0 / 21; unique nonces True, unique prompt sha256 True |
| `cold_start_ready_sec` | 2080.16 s (gate <= 1200) |

## Jobs, Spend & Cleanup

- Inference job: `job_01MAY8BDCG4DZGRQ1T9A9NT3FY` — cancelled, `service_status=DELETED`, cleanup confirmed, replicas active 0 / ready 0; cost $5.4989.
- Bench job: `job_01MAYAJ8ZXK3NQFX6CMFWTKJXG` — completed; cost $0.0136.
- Iteration total: **$8.061403**; loop cumulative: **$8.061403** of $20.00.
- Audit verdict / caveats: see the loop report and iteration audit; 1×H100 measurements are not a 2×H100 pass, and only Stage 1 fast_probe was run.

## Files

- `report.json` — sanitized machine-readable run report
- `benchmark-summary.json` — raw frozen bench evaluation summary
- `monitor-summary.json` — platform `/monitor/metrics` summary (request_metrics_available=false; see report caveats)
- `inference.job.json`, `bench.job.json` — sanitized job request specs
- `recipe-config.json`, `probe-chat.json`, `protocol.json` — configuration/probe/protocol snapshots
- `profile-report.md` — full real torch-profiler time breakdown (single request + C16)

## Change log

Hypothesis: Iteration 1 is observability-only: run the r12-best serving engine configuration (TP1, max_num_batched_tokens=32768, max_num_seqs=64, fp8_per_block weights, fp8 KV, Engram CPU offload, MTP-2, compilation mode 0, FULL_DECODE_ONLY CUDA graphs) with an envloop profile plugin and control endpoint, collect torch profiler traces for a single 99K request and C16 concurrent long-context requests, and measure server-side queue/prefill/decode phase timings plus frozen fast_probe throughput. The profile quantifies GDN, Full Attention, MoE, Engram CPU offload and Python scheduling/queueing to target subsequent iterations.
