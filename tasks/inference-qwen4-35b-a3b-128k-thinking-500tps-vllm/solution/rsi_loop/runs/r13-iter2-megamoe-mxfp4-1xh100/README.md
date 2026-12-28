# r13 Iteration 2 — r13-iter2-megamoe-mxfp4-1xh100

- **Loop**: `qwen4-35b-a3b-128k-roofline90-r13` · **Target layer**: `layer_inference_serving` · **Primary metric**: `throughput_per_gpu_dollar`
- **Decision**: `reject` · **Hardware**: 1× H100 80GB TP1×DP1 (contingency; frozen target 2×H100_SXM)
- **Recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@f085faaf33ea9a94df0aba330fc9da86bf10112be1063e158428ce71711ba320` (commit `45787d5577b8e31ae1c4522d50dee622971a1de7`)

## Parameter & Optimization Diff

| Parameter / Change |
| --- |
| `moe_backend: flashinfer_cutlass -> deep_gemm_mega_moe (native SM90 MegaMoE fused routed experts)` |
| `enable_expert_parallel: false -> true (required for Qwen4ExpMegaMoeBlock)` |
| `quantization_config.moe: unset (inherits fp8_per_block) -> mxfp4 (SM90 MegaMoE weight format; linear remains fp8_per_block)` |
| `gpus: 1 -> 1 (unchanged; 1x H100 contingency)` |
| `max_num_batched_tokens: 32768 -> 32768 (unchanged)` |
| `max_num_seqs: 64 -> 64 (unchanged)` |
| `kv_cache_dtype: fp8 -> fp8 (unchanged)` |
| `engram_config.cpu_offload: true -> true (unchanged)` |
| `speculative_config.num_speculative_tokens: 2 -> 2 (unchanged)` |
| `compilation_config.mode: 0 -> 0 (unchanged)` |
| `compilation_config.cudagraph_mode: FULL_DECODE_ONLY -> FULL_DECODE_ONLY (unchanged)` |
| `enable_profiler: true -> false (observation only off)` |

## Measured Results (frozen fast_probe, 23 requests)

| Metric | Value |
| --- | ---: |
| `throughput_per_gpu_dollar` | **44.6181 TPS/($/hr)** |
| `aggregate_output_tps_c16_min` | 347.5748 tok/s |
| `c16_wall_sec` | [66.13828635215759] |
| `ttft_p95_sec` | 53.0418 s |
| `quality_dev` | 5/5 (pass_rate 1.0) |
| `long_context` | 15/16 answer_ok, 15/16 finish_stop, 16/16 reasoning, 16/16 nonempty |
| `cached_tokens` / unreported | 0 / 21; unique nonces True, unique prompt sha256 True |
| `cold_start_ready_sec` | 631.19 s (gate <= 1200) |

## Jobs, Spend & Cleanup

- Inference job: `job_01MAYF2SSTQXHF3D4H0Y5S11M4` — cancelled, `service_status=DELETED`, cleanup confirmed, replicas active 0 / ready 0; cost $1.950802.
- Bench job: `job_01MAYFRVAXFG7KKV558KRHAWBF` — completed; cost $0.019867.
- Iteration total: **$1.970669**; loop cumulative: **$10.032072** of $20.00.
- Audit verdict / caveats: see the loop report and iteration audit; 1×H100 measurements are not a 2×H100 pass, and only Stage 1 fast_probe was run.

## Files

- `report.json` — sanitized machine-readable run report
- `benchmark-summary.json` — raw frozen bench evaluation summary
- `monitor-summary.json` — platform `/monitor/metrics` summary (request_metrics_available=false; see report caveats)
- `inference.job.json`, `bench.job.json` — sanitized job request specs
- `recipe-config.json`, `probe-chat.json`, `protocol.json` — configuration/probe/protocol snapshots

## Change log

Hypothesis: Profile iteration 1 showed MoE dominated C16 prefill GPU kernel time (46.72%, ~17.06s of 36.51s) with separate scale/expand/GEMM/finalize/router kernels, and eager Python launch overhead was 25.98s CPU runtime (208,964 runtime events). Iteration 2 tested whether routing Qwen4 routed experts to the native SM90 MegaMoE fused kernel via enable_expert_parallel=true, moe_backend=deep_gemm_mega_moe, and online quantization_config.moe=mxfp4 shortens routed-MoE prefill (scale/expand/GEMM/finalize/router) and launch overhead, while preserving quality_dev >=0.85 and long_context 16/16.
