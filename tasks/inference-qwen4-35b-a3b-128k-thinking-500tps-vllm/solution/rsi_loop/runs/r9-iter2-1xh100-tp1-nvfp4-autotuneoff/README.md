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
- Trial `trial_01MASGMZZFZGDC8A7V3RJ1SRAE` never started (`started_at=null`) and was cancelled at
  2026-12-26T17:24:47Z. Job final state: `cancelled`, `allocation_state=released`,
  `service_status=DELETED`, `inference.cleanup_confirmed=true`, replicas 0/0, `finished_at`
  2026-12-26T17:24:47.573556Z, failure object `REPLICA_START_FAILED` (phase `provisioning`,
  retryable true), cost `$0`. Cleanup operation `op_40465b1d8ec49b2b13f3a443` `SUCCEEDED` at
  17:24:47.679932Z with endpoint `ie_140e0533d3eebae5d02c1f20` deleted; 0 GPUs remain in use.
- The RSI iteration 2 `abort_iteration(state="failed", reason="resource_failed")` call was **refused**
  (`unverified resources block abort; record their terminal Job identities first`) because the
  shell-redirected `el job submit` call left an unresolved ledger submit entry (line 24). No
  `report.json` is fabricated for this run. The configuration remains **unverified**; a future loop
  should re-test recipe `b5e45189` on a full-memory H100 node when capacity is free, using bare
  literal `el job submit ... --json` commands without output redirection.

## Files

- [`inference.job.json`](inference.job.json): validated Inference JobSpec submitted as
  `job_01MASGMWTQBM7SM2T615WJE3E8`.
- [`recipe-config.json`](recipe-config.json): serving configuration snapshot built from the recipe
  and Job params (not used for a live run).
