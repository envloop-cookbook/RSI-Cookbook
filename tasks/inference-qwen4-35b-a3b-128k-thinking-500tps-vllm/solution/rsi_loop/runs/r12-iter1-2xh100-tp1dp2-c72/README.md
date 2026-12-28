# r12 iteration 1 — 2×H100 TP1×DP2 FP8-KV MTP2 fast_probe (Roofline-90)

Best measured run from RSI Loop `qwen4-35b-a3b-128k-roofline90-r12`
(iteration 1, target layer `layer_inference_serving` v1). Single variable vs the r8 iteration 1
parent on the unchanged published recipe
`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`:
parallel topology `tensor_parallel_size 2 -> 1`, `data_parallel_size 1 -> 2` (same 2×H100,
single replica, `max_num_batched_tokens = 32768`). Two later r12 iterations were rejected:
iteration 2 changed `moe_backend: flashinfer_cutlass -> deep_gemm` and dropped to 35.9651 TPS/$;
iteration 3 changed `max_num_batched_tokens: 32768 -> 131072` on the baseline recipe and dropped
to 21.9748 TPS/$ (see [`../../reports/performance.md`](../../reports/performance.md)).

## Frozen instrument

- Bench recipe: `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Stage `fast_probe`: 2 warmup + 16 C16 (`c16` rep 1) + 5 `quality_dev` = 23 requests
- Inference job: `job_01MAX4FZK4NMTHPC806YPG9A99` (`trial_01MAX4G5CJEPE4VHDJA9Y4JAQ6`)
- Bench job: `job_01MAX5Q6XG2K3X957P9XTCCYGR` (`trial_01MAX5QAG36T8VECGA6A9TA2NG`), reward 0.614292
- Bench artifact: `envloop://artifacts/envloop/job_01MAX5Q6XG2K3X957P9XTCCYGR-trial_01MAX5QAG36T8VECGA6A9TA2NG-outputs@bf0f978c3099cc61040bd053ea2e44916e8366a78779174dda5b9da39be2d5fa`

## Measured results

| Metric | Value | Roofline-90 gate | Pass |
| --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | **39.4283** TPS/($/hr) | `>= 178.3858` | false |
| `aggregate_output_tps_c16_min` | 614.2922 tok/s (wall 36.650s) | `>= 2779.2501` | false |
| `tps_per_gpu` | 307.1461 tok/s | secondary | — |
| `ttft_p95_sec` | 27.408 s | `<= 4.2017` | false |
| `c16_stability_ratio` | 1.0 | in `[0.90, 1.0]` | true |
| `quality_dev` | 5/5 (1.0) | `>= 0.85` | true |
| `c1_output_tps` | not evaluated in Stage 1 | `>= 1044.3241` | not evaluated |
| `cached_tokens` | 0 (21/23 usage entries omitted `prompt_tokens_details`; unique nonces and prompt SHA-256 true) | `== 0` | true |
| `cold_start_ready_sec` | 970.48 s (`REPLICA_REQUESTED` -> `READY`; 984.32 s from job creation) | `<= 1200` | true |

Long-context: 16/16 requests with exact answer, `finish_reason=stop`, reasoning content and
nonempty final answer; prompt tokens 65,817..123,198; mean completion 1,407.125 tokens.
Stage 1 promotion bar `max(best_c16_min * 1.10, 2779.2501)` = 2779.2501 was not met, so the
Stage 2 full frozen eval (102 requests) was skipped per protocol.

## Jobs, spend, cleanup

- Inference `job_01MAX4FZK4NMTHPC806YPG9A99`: created 2026-12-28T01:33:30Z, scheduled
  01:44:06Z, READY 01:49:54Z, stopped after bench, terminal `cancelled` 02:02:28Z,
  `service_status=DELETED`, replicas active=0 ready=0, `cleanup_confirmed=true`, cost `$6.067782`.
- Bench `job_01MAX5Q6XG2K3X957P9XTCCYGR`: `completed` 01:56:40Z, cost `$0.025067`.
- A first bench attempt `job_01MAX5FY5JT5Q2T6NC7K2ZSXWY` was interrupted by the platform after
  printing its summary and was replaced by the verified job above (C16 599.51 vs 614.29, ~2.4%
  run-to-run variance).
- Iteration total `$6.092849`; r12 loop cumulative across three iterations `$14.201194` of `$35` budget.

## Files

- [`report.json`](report.json): sanitized machine-readable report matching the oracle deliverable.
- [`benchmark-summary.json`](benchmark-summary.json): sanitized copy of the frozen `evaluation/summary.json`.
- [`monitor-metrics-summary.json`](monitor-metrics-summary.json): platform hardware metrics peak summary.
- [`inference.job.json`](inference.job.json), [`bench.job.json`](bench.job.json): validated JobSpecs with placeholders.
- [`recipe-config.json`](recipe-config.json), [`probe-chat.json`](probe-chat.json), [`protocol.json`](protocol.json): deliverables.
