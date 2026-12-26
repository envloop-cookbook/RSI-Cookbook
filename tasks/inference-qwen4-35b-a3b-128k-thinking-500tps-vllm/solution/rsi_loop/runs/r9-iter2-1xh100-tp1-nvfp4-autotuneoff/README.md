# r9 iteration 2 — 1×H100 TP1 NVFP4 KV, autotune disabled (unmeasured, aborted)

Iteration 2 of RSI Loop `qwen4-35b-a3b-128k-roofline90-r9` (target layer
`layer_inference_serving` v2). It was designed as a single-variable follow-up to the historical 1×H100
TP1 r7 v1 baseline recipe `f4aac5cc`:
`kv_cache_dtype: fp8 -> nvfp4` (official Qwen4 H100 override; native NVFP4 K/V is ~1.8× smaller
than FP8 KV), restoring `disable_flashinfer_autotune: false -> true` (default) to revert the rejected
autotune change from iteration 1. Candidate recipe published as
`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@b5e451890fba6572a4da239c6307487a85c3a9ae0fadf66aadc9c38dca3fbeaa`.

## Outcome: no measurement

- Recipe v2 (`b5e45189`, asset `data_01MASGKJR1FY23HJCH0CS5ZG7R`) published 2026-12-26T15:48:00Z after
  a dry-run argv check (`--kv-cache-dtype nvfp4`, `--disable-flashinfer-autotune`) and a smoke probe
  was not possible because the Inference Job never started.
- Inference Job `job_01MASGMWTQBM7SM2T615WJE3E8` (name
  `cookbook-qwen4-35b-a3b-128k-roofline90-r9-i2-nvfp4off1g`, request_id `r9-i2-infer-01`, trial
  `trial_01MASGMZZFZGDC8A7V3RJ1SRAE`) was submitted 2026-12-26T15:48:56Z. It entered
  `PROVISIONING`/`scheduling` and stayed `pending` (`started_at=null`) for 45 m 17 s; the platform
  auto-cancelled it at 2026-12-26T16:34:23Z with **$0 cost**.
- No endpoint (`ie_140e0533d3eebae5d02c1f20`) became READY, no smoke probe ran, no bench Job was
  submitted, and no throughput/TTFT/quality metric exists for this configuration.
- Cleanup operation `op_40465b1d8ec49b2b13f3a443` (kind endpoint) was in `RUNNING` status at the
  time of writing; the Job state was `cancelling`, `service_status=DELETING`,
  `allocation_state=allocated`, `cleanup_confirmed=false`, cost `$0`.

The RSI iteration was closed with `abort_iteration(state="failed", reason="resource_failed")`; no
`report.json` is fabricated for this run. The configuration remains **unverified**; a future loop
should re-test recipe `b5e45189` on a full-memory H100 node when capacity is free.

## Files

- [`inference.job.json`](inference.job.json): validated Inference JobSpec submitted as
  `job_01MASGMWTQBM7SM2T615WJE3E8`.
- [`recipe-config.json`](recipe-config.json): serving configuration snapshot built from the recipe
  and Job params (not used for a live run).
