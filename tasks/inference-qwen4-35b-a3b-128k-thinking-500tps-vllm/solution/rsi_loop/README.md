# RSI-Loop Reports & Results (r9)

Curated RSI-Loop iteration records for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`.

The task protocol was updated to **Roofline-90** (`rsi-cookbook.serving-protocol/v2`): the primary
gate `throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline `envloop-roofline` ideal
ceiling `198.2064` for a 2×H100 SXM bf16 batch-16 preset, with companion gates C16
`>= 2779.2501 tok/s`, TTFT p95 `<= 4.2017 s`, and C1 `>= 1044.3241 tok/s`.

Loop `qwen4-35b-a3b-128k-roofline90-r9` ran one measured iteration on a 1×H100 TP1 node and one
unmeasured iteration that was cancelled in the platform scheduling queue:

- **Iteration 1** (`layer_inference_serving` v1, **reject**): recipe `c72adc18` (FlashInfer autotune
  enabled, FP8 KV, MTP-2) reached **30.1579 TPS/($/hr)** (234.93 tok/s C16 min, TTFT p95 88.935 s,
  wall 100.106 s, quality 5/5, long-context 16/16, `cached_tokens=0`, cold start 968 s). The node
  exposed only 63.29 GiB GPU memory, so the 14.57 GiB KV cache (1,096,399 tokens) forced two-wave
  C16 admission; gates failed and Stage 2 was skipped.
- **Iteration 2** (`layer_inference_serving` v2, **aborted unmeasured / resource_failed**): recipe
  `b5e45189` (`kv_cache_dtype: fp8 -> nvfp4`, `disable_flashinfer_autotune: true`) was published and
  its Inference Job submitted, but the Job stayed in the scheduling queue 45 m 17 s and was
  platform-cancelled at 16:34:23Z with **$0 cost**. No metric was measured.

Loop spend was **$2.787134 of $35.00** (iteration 1 only; iteration 2 $0) with **0 active GPU Jobs**
remaining: iteration 2 Job is `cancelled`, endpoint deleted, cleanup operation `SUCCEEDED`,
`inference.cleanup_confirmed=true`. The RSI iteration 2 abort and `finish_loop` could not be recorded
because the shell-redirected `el job submit` calls left three unresolved ledger submit entries
(needing a project-administrator attestation through the public Loop API).

- [`reports/performance.md`](reports/performance.md): Roofline-90 derivation, parameter/optimization
  diff for both iterations, measured results plus historical r7/r8 references, jobs, spend, cleanup,
  verdict and next steps.
- [`results/summary.json`](results/summary.json): sanitized machine-readable summary (Roofline basis
  and gates, latest measured iteration metrics, iteration history, job ids, spend, cleanup, sources).
- [`runs/r9-iter1-1xh100-tp1-autotune/`](runs/r9-iter1-1xh100-tp1-autotune/README.md): measured
  1×H100 TP1 fast_probe run report, sanitized summary and reference oracle deliverable
  (`report.json`), validated job/config/protocol snapshots.
- [`runs/r9-iter2-1xh100-tp1-nvfp4-autotuneoff/`](runs/r9-iter2-1xh100-tp1-nvfp4-autotuneoff/README.md):
  unmeasured iteration 2 record (published recipe `b5e45189`, queued/cancelled Inference Job, $0).
- [`runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/`](runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md): previous
  Roofline-90 loop's latest measured run (2×H100 TP2, 30.36 TPS/$, reject).
- [`runs/iter1-2xh100-tp2-fp8-opt1/`](runs/iter1-2xh100-tp2-fp8-opt1/README.md): historical 102-request
  evaluation retained for comparison (recipe `207e2f83...`).
- [`../recipe/`](../recipe/README.md): source of the published candidate recipe
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@b5e451890fba6572a4da239c6307487a85c3a9ae0fadf66aadc9c38dca3fbeaa`
  (previous measured version `c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`).
