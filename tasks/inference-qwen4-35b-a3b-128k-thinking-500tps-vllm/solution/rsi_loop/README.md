# RSI-Loop Reports & Results

Curated RSI-Loop iteration records for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`.

The task protocol is **Roofline-90** (`rsi-cookbook.serving-protocol/v2`): the primary gate
`throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline `envloop-roofline` ideal
ceiling `198.2064` for a 2×H100 SXM bf16 batch-16 preset, with companion gates C16
`>= 2779.2501 tok/s`, TTFT p95 `<= 4.2017 s`, and C1 `>= 1044.3241 tok/s`.

The latest loop `qwen4-35b-a3b-128k-roofline90-r10` ran iteration 1 (`layer_inference_serving` v1).
It planned a 2×H100 TP1×DP2 experiment, but all five 2×H100 submissions failed in infrastructure
before serving (4 nodes with NVIDIA driver `12080` incompatible with the torch cu13.2 image; 1
`REPLICA_SUBMIT_FAILED`; all $0 and cleaned up). The measured contingency **1×H100 TP1×DP1**
fallback (recipe `c72adc18`, `max_num_batched_tokens=32768`) reached **56.8992 TPS/($/hr)**
(C16 `443.245 tok/s`, TTFT p95 `39.303 s`, quality 5/5, long-context 16/16, cold-prefix 0 cached),
failing the Roofline-90 gates decisively; iteration 1 was recorded **reject**, Stage 2 was skipped,
and total loop spend was $5.127697 of $35.00 with 0 active GPU Jobs remaining. The planned DP2
hypothesis remains untested.

- [`reports/performance.md`](reports/performance.md): Roofline-90 derivation, planned vs executed
  deviation, parameter/optimization diff, measured results for r10 iteration 1 with historical r7/r8
  comparisons, engine/KV evidence, jobs, spend, cleanup, verdict and next steps.
- [`results/summary.json`](results/summary.json): sanitized machine-readable summary (Roofline basis
  and gates, latest iteration metrics, job ids, spend, cleanup, sources).
- [`runs/r10-iter1-1xh100-tp1-32768/`](runs/r10-iter1-1xh100-tp1-32768/README.md): latest measured
  run report, frozen fast_probe summary, sanitized engine evidence, validated job/config/protocol
  snapshots and the sanitized reference oracle deliverable (`report.json`).
- [`runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/`](runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md): prior
  Roofline-90 iteration record (2×H100 TP2, 30.36 TPS/$).
- [`runs/iter1-2xh100-tp2-fp8-opt1/`](runs/iter1-2xh100-tp2-fp8-opt1/README.md): historical
  pre-Roofline-90 full 102-request evaluation retained for comparison (recipe `207e2f83...`).
- [`../recipe/`](../recipe/README.md): source of the published candidate recipe
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`.
