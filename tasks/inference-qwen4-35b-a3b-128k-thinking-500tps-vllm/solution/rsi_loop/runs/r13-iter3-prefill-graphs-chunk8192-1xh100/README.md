# r13 Iteration 3 — r13-iter3-prefill-graphs-chunk8192-1xh100

- **Loop**: `qwen4-35b-a3b-128k-roofline90-r13` · **Target layer**: `layer_inference_serving` · **Primary metric**: `throughput_per_gpu_dollar`
- **Decision**: `reject` · **Hardware**: 1× H100 80GB TP1×DP1 (contingency; frozen target 2×H100_SXM)
- **Recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@9bd5c24b6bf9a3db4615a7fad92aad0b5df6d291ff378197065d53133dec5de6` (commit `d3cfac2d5217d674b8eace58c61aadf9cf15b6fa`)

## Parameter & Optimization Diff

| Parameter / Change |
| --- |
| `compilation_config.cudagraph_mode: FULL_DECODE_ONLY -> FULL_AND_PIECEWISE (enable breakable prefill CUDA graphs for eager prefill launch overhead)` |
| `compilation_config.max_prefill_cudagraph_capture_tokens: unset -> 8192 (capture prefill token grid up to chunk size)` |
| `max_num_batched_tokens: 32768 -> 8192 (downward probe for head-of-line/queue and 80GB VRAM pressure; coupled with 8192-token prefill graph capture)` |
| `moe_backend: deep_gemm_mega_moe -> flashinfer_cutlass (revert rejected iteration 2 MegaMoE)` |
| `enable_expert_parallel: true -> false (revert rejected iteration 2 MegaMoE)` |
| `quantization_config.moe: mxfp4 -> unset (inherits fp8_per_block; revert rejected iteration 2 MXFP4 MoE)` |
| `compilation_config.mode: 0 -> 0 (unchanged; Qwen4 breakable cudagraph resolves torch.compile mode to NONE)` |
| `gpus: 1 -> 1 (unchanged; 1x H100 contingency)` |
| `max_num_seqs: 64 -> 64 (unchanged)` |
| `gpu_memory_utilization: 0.94 -> 0.94 (unchanged)` |
| `kv_cache_dtype: fp8 -> fp8 (unchanged)` |
| `engram_config.cpu_offload: true -> true (unchanged)` |
| `speculative_config.num_speculative_tokens: 2 -> 2 (unchanged)` |

## Measured Results (frozen fast_probe, 23 requests)

| Metric | Value |
| --- | ---: |
| `throughput_per_gpu_dollar` | **29.1935 TPS/($/hr)** |
| `aggregate_output_tps_c16_min` | 227.4177 tok/s |
| `c16_wall_sec` | [95.84128522872925] |
| `ttft_p95_sec` | 87.4962 s |
| `quality_dev` | 5/5 (pass_rate 1.0) |
| `long_context` | 16/16 answer_ok, 16/16 finish_stop, 16/16 reasoning, 16/16 nonempty |
| `cached_tokens` / unreported | 0 / 21; unique nonces True, unique prompt sha256 True |
| `cold_start_ready_sec` | 927.46 s (gate <= 1200) |

## Jobs, Spend & Cleanup

- Inference job: `job_01MAYHAD2DC9X4JGTXND2FNHNR` — cancelled, `service_status=DELETED`, cleanup confirmed, replicas active 0 / ready 0; cost $2.795212.
- Bench job: `job_01MAYJARH9DNJ9SV6TJ68ZXAJC` — completed; cost $0.025467.
- Iteration total: **$2.820679**; loop cumulative: **$12.852751** of $20.00.
- Audit verdict / caveats: see the loop report and iteration audit; 1×H100 measurements are not a 2×H100 pass, and only Stage 1 fast_probe was run.

## Files

- `report.json` — sanitized machine-readable run report
- `benchmark-summary.json` — raw frozen bench evaluation summary
- `monitor-summary.json` — platform `/monitor/metrics` summary (request_metrics_available=false; see report caveats)
- `inference.job.json`, `bench.job.json` — sanitized job request specs
- `recipe-config.json`, `probe-chat.json`, `protocol.json` — configuration/probe/protocol snapshots

## Change log

Hypothesis: Profile iteration 1 showed eager C16 prefill spent 25.98s CPU runtime (25.98s launch, 208,964 runtime events) against 36.51s GPU kernel time, and C16 queue wait was 77.4% of mean TTFT (14.58s of 18.82s) with MoE/FA/GDN dominating GPU kernels. Iteration 3 tested whether enabling breakable prefill CUDA graphs via compilation_config.cudagraph_mode=FULL_AND_PIECEWISE with max_prefill_cudagraph_capture_tokens=8192, coupled with downward max_num_batched_tokens 32768 -> 8192 (to expose head-of-line blocking and 80GB VRAM pressure), shortens eager prefill launch and scheduler queue delay while preserving quality_dev >=0.85 and long_context 16/16. Qwen4 auto-enables breakable cudagraph and forces torch.compile mode=NONE, so mode=0 was retained and the graph lever was FULL_AND_PIECEWISE + prefill capture cap 8192. The rejected iteration 2 MegaMoE settings were reverted first.
