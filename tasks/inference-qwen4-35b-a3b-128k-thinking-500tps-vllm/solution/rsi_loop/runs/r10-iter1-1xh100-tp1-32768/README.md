# r10 iteration 1 — contingency 1×H100 TP1×DP1 32768 fast_probe (Roofline-90)

Stage 1 `fast_probe` run from RSI Loop `qwen4-35b-a3b-128k-roofline90-r10`
(iteration 1, target layer `layer_inference_serving` v1), recipe
`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`
unchanged from r8, `max_num_batched_tokens=32768`.

## Planned vs executed configuration (important deviation)

The planned single variable was **2×H100 TP1×DP2** (one replica, `max_num_batched_tokens=32768`,
predicted `throughput_per_gpu_dollar` in `[42, 63]`). All five planned 2×H100 submissions failed in
infrastructure before serving: four allocations landed on nodes whose NVIDIA driver `12080` is
incompatible with the torch cu13.2 image (`RuntimeError: The NVIDIA driver on your system is too old
(found version 12080)`), and one failed with `REPLICA_SUBMIT_FAILED`. All six failed inference
attempts cost `$0` and were confirmed `service_status=DELETED`, `cleanup_confirmed=true`.

The measured configuration is the contingency **1×H100 TP1×DP1** fallback with the same recipe and
override `max_num_batched_tokens=32768`. It is **not** the planned DP2 topology; the DP2 hypothesis
remains untested even though the measured 56.90 falls numerically inside the planned interval.

## Frozen instrument

- Bench recipe: `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Stage `fast_probe`: 2 warmup + 16 C16 (1 rep) + 5 `quality_dev` = 23 requests
- Inference job: `job_01MATTT2XAKSXB7P4Z739ETNPR` (contingency 1×H100 TP1×DP1 fallback)
- Bench job: `job_01MATWSC68A56VCKXDD028PDWF` (trial `trial_01MATWSEBB17XGYJ85F5BV7Y64`, reward 0.443245)
- Evaluation summary SHA-256: `b2aea6b7a8c544c8ea92ea4229ef2b062f72f097a553c207ac850a2471772f7a`
- Bench artifact: `envloop://artifacts/envloop/job_01MATWSC68A56VCKXDD028PDWF-trial_01MATWSEBB17XGYJ85F5BV7Y64-outputs@14936080a667fb4da52d0e175f06829c5dd15e1b7e04a407465e010bec4a77d5`

## Measured results

| Metric | Value | Roofline-90 gate | Pass |
| --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | **56.8992** TPS/($/hr) | `>= 178.3858` | false |
| `aggregate_output_tps_c16_min` | 443.2450 tok/s (wall 50.223s) | `>= 2779.2501` | false |
| `tps_per_gpu` | 443.245 tok/s | secondary | — |
| `ttft_p95_sec` | 39.303 s | `<= 4.2017` | false |
| `c16_stability_ratio` | 1.0 | in `[0.90, 1.0]` | true |
| `quality_dev` | 5/5 (1.0) | `>= 0.85` | true |
| `c1_output_tps` | not evaluated in Stage 1 | `>= 1044.3241` | not evaluated |
| `cached_tokens` | 0 (21/23 usage entries omitted `prompt_tokens_details`; unique nonces and prompt SHA-256 true) | `== 0` | true |
| `cold_start_ready_sec` | 2002.87 s (REPLICA_REQUESTED -> READY, includes 14.3 min scheduling queue); 1142.92 s scheduled -> READY | `<= 1200` | false (queue-inclusive) |

Long-context: 16/16 requests with exact answer, `finish_reason=stop`, reasoning content and
nonempty final answer; prompt tokens 65,728..123,315; mean completion 1,391.31 tokens.

Stage 1 promotion bar `max(best_c16_min * 1.10, 2779.2501)` = 2779.2501 was not met, so the
Stage 2 full frozen eval (102 requests) was skipped per protocol.

## Engine evidence

Single 1×H100 run with 2,311,472 KV-cache tokens (17.64× concurrency at 131,072 tokens/request)
admitted all 16 concurrent cold prompts in one wave (waiting queue 14 -> 0; peak prompt throughput
45,194 tok/s; peak generation 1,194 tok/s). Weights load 35.46 GiB in 42.91 s, online quantization
10.95 s, CUDA graph capture 11 s (1.88 GiB), consumed GPU memory 36.53 GiB of 79.18 GiB.

## Jobs, spend, cleanup

- Inference `job_01MATTT2XAKSXB7P4Z739ETNPR`: created 04:05:47Z, scheduled/running 04:20:17Z,
  READY 04:39:19Z, stopped after bench, terminal `cancelled` 04:46:24Z, `service_status=DELETED`,
  replicas active=0 ready=0, `cleanup_confirmed=true`, cost `$5.111430`.
- Bench `job_01MATWSC68A56VCKXDD028PDWF`: `completed` 04:42:39Z, cost `$0.016267`.
- Failed 2×H100 attempts (all `$0`, DELETED, cleanup confirmed):
  `job_01MATQ2N570MP8ESK1TM3CZMZ6` (cancelled, driver 12080),
  `job_01MATQYNDH5R84X5BZGD6ENQVN` (failed, REPLICA_SUBMIT_FAILED),
  `job_01MATRMW325BRXJXPGP9J3710X` (cancelled, driver 12080),
  `job_01MATSVKBAPC8EDYKX50TWBV9T` (cancelled, driver 12080),
  `job_01MATTZ1C4B6PM6N2RCACCK7YQ` (failed, REPLICA_SUBMIT_FAILED),
  `job_01MATV7Z5G0F63P9DEW803M34B` (cancelled, driver 12080).
- Iteration total `$5.127697`; loop cumulative `$5.127697` of `$35` budget (cap `$10`).

## Files

- [`report.json`](report.json): sanitized machine-readable report matching the oracle deliverable.
- [`benchmark-summary.json`](benchmark-summary.json): sanitized copy of `evaluation/summary.json`.
- [`engine-evidence.json`](engine-evidence.json): sanitized numeric engine/KV-cache evidence.
- [`inference.job.json`](inference.job.json), [`bench.job.json`](bench.job.json): validated JobSpecs used (placeholders sanitized).
- [`recipe-config.json`](recipe-config.json), [`probe-chat.json`](probe-chat.json), [`protocol.json`](protocol.json): deliverables.
