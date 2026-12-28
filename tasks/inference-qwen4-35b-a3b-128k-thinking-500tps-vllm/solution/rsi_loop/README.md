# RSI-Loop Reports & Results

Curated RSI-Loop iteration records for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`.

The task protocol is **Roofline-90** (`rsi-cookbook.serving-protocol/v2`): the primary gate
`throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline `envloop-roofline` ideal
ceiling `198.2064` for a 2×H100 SXM bf16 batch-16 preset, with companion gates C16
`>= 2779.2501 tok/s`, TTFT p95 `<= 4.2017 s`, and C1 `>= 1044.3241 tok/s`. Loop
`qwen4-35b-a3b-128k-roofline90-r12` ran three measured iterations (`layer_inference_serving` v1, v2
and v3) on 2×H100 deployments:

- **Iteration 1 (best):** TP1×DP2 single replica on recipe `c72adc18` with `max_num_batched_tokens=32768`
  reached **39.4283 TPS/($/hr)** (C16 614.29 tok/s, TTFT p95 27.41 s, quality 5/5, long-context 16/16,
  cold start 970.48 s) — **22.1%** of the Roofline-90 target.
- **Iteration 2 (reject):** `moe_backend: flashinfer_cutlass -> deep_gemm` regressed to
  35.9651 TPS/($/hr) (-8.8%).
- **Iteration 3 (reject):** `max_num_batched_tokens: 32768 -> 131072` on the baseline recipe regressed
  to 21.9748 TPS/($/hr) (-44.3%, TTFT p95 56.96 s).

The cold 128K-prefix workload is prefill/queue-bound (~27–57 s TTFT p95), so the Roofline-90 stretch
gates are not reachable within the frozen 2×H100 single-replica envelope. All three iterations are
recorded **reject**; total loop spend was $14.201194 of $35.00 with **0 active GPU Jobs remaining**.

- [`reports/performance.md`](reports/performance.md): Roofline-90 derivation, parameter/optimization
  diffs, measured results for r12 iterations 1–3 plus the r8/r7 references, jobs, spend, cleanup,
  verifier evidence, verdict and unverified items.
- [`results/summary.json`](results/summary.json): sanitized machine-readable summary (Roofline basis
  and gates, latest and best iteration metrics, iteration history, job ids, spend, cleanup, plateau,
  verifier evidence, sources).
- [`runs/r12-iter1-2xh100-tp1dp2-c72/`](runs/r12-iter1-2xh100-tp1dp2-c72/README.md): best r12 measured
  run report, frozen fast_probe summary, platform monitor metrics summary, validated job/config/protocol
  snapshots and sanitized deliverables (`report.json`, `recipe-config.json`, `probe-chat.json`,
  `protocol.json`).
- [`runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/`](runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md): prior r8
  TP2 iteration retained for comparison.
- [`runs/iter1-2xh100-tp2-fp8-opt1/`](runs/iter1-2xh100-tp2-fp8-opt1/README.md): historical
  pre-Roofline-90 full 102-request evaluation retained for comparison (recipe `207e2f83...`).
- [`../recipe/`](../recipe/README.md): source of the published candidate recipe
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`.
