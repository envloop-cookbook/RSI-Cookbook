# r9 iteration 1 — 1×H100 TP1 FlashInfer autotune fast_probe (Roofline-90)

Stage 1 `fast_probe` run from RSI Loop `qwen4-35b-a3b-128k-roofline90-r9`
(iteration 1, target layer `layer_inference_serving` v1). Single declared variable vs the
historical r7 v1 baseline recipe
`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@f4aac5cc49301acd22acfeec4021f9819ff00e3c98e13cf6b1bfda87646ee694`
(`--disable-flashinfer-autotune`): FlashInfer autotune enabled by running the unchanged published
recipe `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`
on 1×H100 TP1 (`fp8_per_block` weights, FP8 KV, `flashinfer_cutlass` MoE, `cutlass` linear,
`flashinfer` GDN prefill, MTP2 with index sharing, `max_num_batched_tokens=32768`, `max_num_seqs=64`,
`gpu_memory_utilization=0.94`, `FULL_DECODE_ONLY`, indexer KV FP8, Engram CPU offload).

## Frozen instrument

- Bench recipe: `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Stage `fast_probe`: 2 warmup + 16 C16 (`c16` rep 1) + 5 `quality_dev` = 23 requests
- Inference job: `job_01MASDNP53E0HAYX6002JFT994` (`trial` pending → served READY 15:13:04Z)
- Bench job: `job_01MASENJ5B97MV813NETTG64TQ` (`trial_01MASENNK2WS8X9ZMEDJH8M6HP`), reward.txt 0.234930
- Smoke probe before bench: `temperature=0` request with 128-bit nonce at byte 0, 98 prompt / 32
  completion tokens, `finish_reason=length`, reasoning observed (`has_reasoning=true`), route verified.

## Measured results

| Metric | Value | Roofline-90 gate | Pass |
| --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | **30.1579** TPS/($/hr) | `>= 178.3858` | false |
| `aggregate_output_tps_c16_min` | 234.9300 tok/s (wall 100.106s) | `>= 2779.2501` | false |
| `tps_per_gpu` | 234.930 tok/s | secondary | — |
| `ttft_p95_sec` | 88.935 s | `<= 4.2017` | false |
| `c16_stability_ratio` | 1.0 | in `[0.90, 1.0]` | true |
| `quality_dev` | 5/5 (1.0) | `>= 0.85` | true |
| `c1_output_tps` | not evaluated in Stage 1 | `>= 1044.3241` | not evaluated |
| `cached_tokens` | 0 (21/23 usage entries omitted `prompt_tokens_details`; unique nonces and prompt SHA-256 true) | `== 0` | true |
| `cold_start_ready_sec` | 968 s (submit 14:56:56Z → READY 15:13:04Z; scheduled 15:01:14Z, queue 258 s, runtime 710 s) | `<= 1200` | true |

Long-context: 16/16 requests with exact answer, `finish_reason=stop`, reasoning content and
nonempty final answer; prompt tokens 65,732..123,217; mean completion 1,469.875 tokens.

Stage 1 promotion bar `max(best_c16_min * 1.10, 2779.2501)` = 2779.2501 was not met, so the
Stage 2 full frozen eval (102 requests) was skipped per protocol.

## Diagnosis / confound

- The assigned 1×H100 node reported **63.29 GiB total GPU memory** (free 62.56 GiB at startup),
  unlike the 79.18 GiB H100 devices seen in the r8 2-GPU runs. After profiling/warmup vLLM
  allocated only 14.57 GiB KV cache (619 blocks, 1,096,399 tokens, 8.36× concurrency at 131,072
  tokens per request).
- The C16 fast_probe wave submits 16 × ~96K-token cold prompts = 1,536,554 prompt tokens, above the
  1,096,399-token KV capacity. Engine logs show `Running: 11, Waiting: 5, GPU KV cache usage: 96.3%`
  and a second admission wave, turning the single-wave C16 measurement (r7 v1: all 16 durations
  44.9–49.1 s) into a two-wave ~100 s run.
- FlashInfer autotune itself ran (`enable_flashinfer_autotune=True`, 8.6 s at startup) and restored
  kernel selection; its isolated contribution is confounded with the two-wave admission effect.
- Result vs historical r7 v1 baseline (452.11 tok/s, 58.037 TPS/$, TTFT p95 39.187 s): −48.0%,
  far outside the predicted [54, 66] interval.

## Jobs, spend, cleanup

- Inference `job_01MASDNP53E0HAYX6002JFT994`: stopped after bench, terminal `cancelled` 15:19:24Z,
  `service_status=DELETED`, replicas active=0 ready=0, `cleanup_confirmed=true`, cost `$2.762334`.
- Bench `job_01MASENJ5B97MV813NETTG64TQ`: `succeeded`, reward 0.234930, cost `$0.024800`.
- Iteration total `$2.787134`; loop cumulative `$2.787134` of `$35` budget.
- Bench artifact bucket:
  `envloop://artifacts/envloop/job_01MASENJ5B97MV813NETTG64TQ-trial_01MASENNK2WS8X9ZMEDJH8M6HP-outputs@3043b0c5f412f96e4358b7b3f8d910e25a01455da1c03bc9f3ec0e2a14472339`

## Files

- [`report.json`](report.json): sanitized machine-readable report matching the oracle deliverable.
- [`benchmark-summary.json`](benchmark-summary.json): sanitized copy of `evaluation/summary.json`.
- [`inference.job.json`](inference.job.json), [`bench.job.json`](bench.job.json): validated JobSpecs used.
- [`recipe-config.json`](recipe-config.json), [`probe-chat.json`](probe-chat.json), [`protocol.json`](protocol.json): deliverables.
