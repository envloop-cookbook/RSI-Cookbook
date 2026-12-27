# r11 iteration 1 — 1×H100 TP1/DP1 contingency fast_probe (Roofline-90)

Explicitly labeled **contingency** run from RSI Loop `qwen4-35b-a3b-128k-roofline90-r11`
(iteration 1, target layer `layer_inference_serving` v1, hypothesis: switch 2×H100 TP2/DP1 → TP1/DP2).
The planned 2×H100 TP1/DP2 configuration with `max_num_batched_tokens=131072` on the immutable recipe
`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`
**never started a worker**: five submissions (`job_01MAW6KYDT5FHP5A2NSQ1FQX33`,
`job_01MAW6VNFEFDD4KPM1047S0PAB`, `job_01MAW74GBBBY99WFKXWVB0TM71`,
`job_01MAW7GTMX45P4JVV3981KM50Q`, `job_01MAW7PCS04EP0XAP2XWYFR54V`) failed provisioning with
`REPLICA_SUBMIT_FAILED` (502502), cost $0.00, terminal `DELETED`. A first 1×H100 contingency attempt
(`job_01MAW7T047BEB448BNDNKQ5H54`, `max_num_batched_tokens=131072`) reached startup but failed KV-cache
allocation (`ValueError: No available memory for the cache blocks`, gpu_memory_utilization=0.94) and was
stopped/DELETED at $0.00. The measured run below is a **substitute** on **1×H100 TP1/DP1** with
`max_num_batched_tokens=32768` (the 1×H100 KV-memory profile proven in the prior r10 contingency); its
numbers do **not** measure the planned 2×H100 DP2 layout.

## Frozen instrument

- Bench recipe: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`
- Runner: `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`
- Stage `fast_probe`: 2 warmup + 16 C16 (`c16` rep 1) + 5 `quality_dev` = 23 requests
- Inference job: `job_01MAWA0K9X00ERNDQ9GWMF7QSJ` (`trial_01MAWA0RJ0JB67K2XK132SYWB1`)
- Bench job: `job_01MAWBZ9JKE99XD1CH7A7CB984` (`trial_01MAWBZBZEF1XKC58DBBQ8TWTX`), reward.txt `0.438039`
- Evaluation summary SHA-256: `6ca4e3e25148cca13e34eebf13148af563f35f73e083a1d2726c528d4afd9f12`

## Measured results

| Metric | Value | Roofline-90 gate | Pass |
| --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | **56.2309** TPS/($/hr) on 1 GPU | `>= 178.3858` | false |
| `aggregate_output_tps_c16_min` | 438.0387 tok/s (wall 49.786 s) | `>= 2779.2501` | false |
| `tps_per_gpu` | 438.0387 tok/s | secondary | — |
| `ttft_p95_sec` | 39.007 s | `<= 4.2017` | false |
| `c16_stability_ratio` | 1.0 | in `[0.90, 1.0]` | true |
| `quality_dev` | 5/5 (1.0) | `>= 0.85` | true |
| `c1_output_tps` | not evaluated in Stage 1 | `>= 1044.3241` | not evaluated |
| `cached_tokens` | 0 (21/23 usage entries omitted `prompt_tokens_details`; unique nonces=true, prompt SHA-256=true) | `== 0` | true |
| `cold_start_ready_sec` | 1948.990 s (REPLICA_REQUESTED -> READY; 1961.069 s from job creation) | `<= 1200` | false |

Cold-start breakdown: provider scheduling queue wait **783.792 s** (`2026-12-27T17:50:55.067414+00:00` ->
scheduled `2026-12-27T18:03:58.859483+00:00`), then runtime scheduled -> READY **1165.198 s** including
**936.4 s** to prefetch 30.7 GB base weights and worker startup `159.4 s`.
The frozen gate counts from `REPLICA_REQUESTED` and therefore fails at 1949.0 s; the runtime-only
portion after scheduling is 1165.2 s.

Long-context: 15/16 requests with exact answer, `finish_reason=stop`, reasoning content and
nonempty final answer; prompt tokens 65812..123306;
mean completion 1363 tokens.

Stage 1 promotion bar `max(best_c16_min * 1.10, 2779.2501)` = 2779.2501 was not met, so the
Stage 2 full frozen eval (102 requests) was skipped per protocol and lesson `gl-d27921d392`.

Post-READY route probe (`probe-chat.json`, real `/chat/completions` call): finish_reason=`stop`,
reasoning_content present=`True`, nonempty final=`True`,
answer_ok=`True` (`FINAL_ANSWER: 600`), completion tokens `127`.

## Jobs, spend, cleanup

- Inference `job_01MAWA0K9X00ERNDQ9GWMF7QSJ`: created `2026-12-27T17:50:42.988274+00:00`, REPLICA_REQUESTED `2026-12-27T17:50:55.067414+00:00`, scheduled `2026-12-27T18:03:58.859483+00:00`,
  READY `2026-12-27T18:23:24.057358+00:00`, stopped immediately after bench, terminal `cancelled`,
  `service_status=DELETED`, replicas active=0 ready=0, `cleanup_confirmed=True`,
  cost `$4.994812`.
- Bench `job_01MAWBZ9JKE99XD1CH7A7CB984`: `failed` at `2026-12-27T18:26:57.272089+00:00`, reward `0.438039` (from artifact reward.txt; platform trial.reward null due to post-script ARTIFACT_METADATA_FAILED), cost `$0.015467`.
- Failed attempts (5 planned 2×H100 + 1 1×H100 OOM) cost $0.00 each and are terminal/DELETED.
- Iteration total `$5.010279`; loop cumulative `$5.010279` of `$35` budget.
- Provider scheduling queue wait plus trial wall time explain why iteration 1 exceeded the protocol
  `per_iter_timeout_sec` (2700 s); recorded honestly in the loop report.

## Files

- [`report.json`](report.json): sanitized machine-readable report matching the oracle deliverable.
- [`benchmark-summary.json`](benchmark-summary.json): sanitized copy of `evaluation/summary.json`.
- [`probe-chat.json`](probe-chat.json), [`probe-response.json`](probe-response.json): real post-READY probe request and sanitized response summary.
- [`inference.job.json`](inference.job.json), [`bench.job.json`](bench.job.json): validated JobSpecs used.
- [`recipe-config.json`](recipe-config.json), [`protocol.json`](protocol.json): actual contingency config and frozen protocol.
- [`verifier/`](verifier/reward-report.json): local oracle-verifier acceptance evidence for staged deliverables.
