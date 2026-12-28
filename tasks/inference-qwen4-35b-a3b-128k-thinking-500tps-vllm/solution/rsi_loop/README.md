# RSI-Loop Reports & Results

Curated RSI-Loop iteration records for `envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm`.

## Latest Loop — r13 (`qwen4-35b-a3b-128k-roofline90-r13`)

Profile-driven optimization of `layer_inference_serving` for `Qwen/Qwen4-35B-A3B@849378c8…` under
the frozen Roofline-90 protocol (`rsi-cookbook.serving-protocol/v2`): 128K context, thinking mode,
strict cold prefix (`enable_prefix_caching=false`), single replica on 1–2×H100. Started from the r12
best measured baseline **39.4283 TPS/($/hr)** (2×H100, C16 614.29 tok/s, TTFT p95 27.41 s, quality
5/5, long-context 16/16) toward the Roofline-90 acceptance **178.3858 TPS/($/hr)** (ideal ceiling
198.2064).

**Method:** Iteration 1 captured real torch-profiler + server `/metrics` + platform monitor timing on
the unchanged r12-best engine configuration (1×H100 TP1×DP1 contingency) before any tuning. The
profile quantified single-request and C16 time across **MoE (48.41% / 46.71%)**, **Full Attention
(24.10% / 25.66%)**, **GDN (14.25% / 17.57%)**, **Engram CPU offload (0.69% / 0.73%, sync wait
0.198 ms, 0 explicit H2D/D2H bytes)**, and **Python scheduling/queueing (C16 queue wait 14.58 s =
77.4% of mean TTFT 18.82 s; eager prefill CPU launch 25.98 s / 208,964 events)**. C16 GPU kernel
time is **99.51% prefill**; Engram CPU offload is not the bottleneck and `cpu_offload=false` is
infeasible on 1×H100 (VRAM peak 97.77%).

**Measured iterations (all 1×H100 TP1×DP1 contingency; frozen target 2×H100_SXM unavailable):**

| Iter | Change (single variable or coupled probe) | TPS/($/hr) | C16 tok/s | TTFT p95 | Quality / LC | Cold start | Decision |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| 1 | Profile baseline = r12-best engine args (`max_num_batched_tokens=32768`, MTP-2, FP8 KV, Engram offload, mode 0); profiler observability only | **61.1168** (+55.0% vs 39.4283) | 476.10 | 38.65 s | 5/5 · 16/16 | 2080.16 s FAIL (936 s queue) | inconclusive |
| 2 | MoE hotspot: MegaMoE `deep_gemm_mega_moe` + `enable_expert_parallel=true` + `quantization_config.moe=mxfp4` | 44.6181 (-27.0%) | 347.57 | 53.04 s | 5/5 · **15/16 FAIL** | 631.19 s | reject |
| 3 | Eager launch + queue: prefill breakable CUDA graphs `FULL_AND_PIECEWISE` + capture 8192 + `max_num_batched_tokens=8192` (coupled) | 29.1935 (-52.2%) | 227.42 | 87.50 s | 5/5 · 16/16 | 927.46 s | reject |
| 4 | Full Attention/QSA KV: `kv_cache_dtype=nvfp4` (indexer fp8), revert iter3 to FP8 baseline | 35.8461 (-41.3%) | 279.24 | 62.19 s | 5/5 · 16/16 | 565.85 s | reject |
| 5 | Decode tail: `num_speculative_tokens=3` (MTP-3) on restored FP8 baseline | **unmeasured** ($0) | — | — | — | stopped before READY | startup failed |

**Best r13 measured result: 61.1168 TPS/($/hr)** on **1×H100** — +55.0% per-GPU-dollar vs the r12
baseline reference, but total C16 476.10 tok/s is 22.5% below r12's 2×H100 614.29 tok/s, and the
result is **34.3% of the Roofline-90 target**; no frozen Roofline-90 hard gate passed. Iterations 1–4
were closed with runtime artifacts; iteration 5 (job `job_01MAYRK0VGND5B8VMM4GAX208A`) stopped before
READY with `502506 REPLICA_START_FAILED`, $0 cost, no Bench Job and no measured value. Loop spend is
**$14.846853 of $20.00** (remaining $5.153147), all GPU Jobs terminal and released (0 active). Local
iteration 5 remains active/unmeasured and public Loop closure is blocked by 15 unresolved historical
submission-ledger rows requiring a **personal project administrator** `operator_attested`
reconciliation exception (service account received HTTP 403 `RSI_RECONCILIATION_FORBIDDEN`); all 45
known Jobs are release-verified in scan plan `rec_78321b83854b4e4a92a52fd10d733729`.

- [`reports/r13-performance.md`](reports/r13-performance.md) / [`reports/performance.md`](reports/performance.md):
  full r13 report — real profile breakdown, Roofline-90 derivation, per-iteration parameter diffs and
  metrics vs r12 baseline, gate/verifier evidence, monitor summaries, jobs, spend, cleanup, iteration 5
  startup failure, closure blocker, limitations.
- [`results/summary.json`](results/summary.json): sanitized machine-readable r13 loop summary (loop id,
  objective, gates, iteration metrics, monitor/profile summaries, jobs, spend, cleanup, closure state,
  historical r8 reference).
- [`runs/r13-iter1-profile-1xh100-fp8/`](runs/r13-iter1-profile-1xh100-fp8/README.md): profiled
  baseline + frozen fast_probe (`report.json`, `benchmark-summary.json`, `monitor-summary.json`,
  `profile-report.md`, job/config snapshots).
- [`runs/r13-iter2-megamoe-mxfp4-1xh100/`](runs/r13-iter2-megamoe-mxfp4-1xh100/README.md),
  [`runs/r13-iter3-prefill-graphs-chunk8192-1xh100/`](runs/r13-iter3-prefill-graphs-chunk8192-1xh100/README.md),
  [`runs/r13-iter4-nvfp4-kv-1xh100/`](runs/r13-iter4-nvfp4-kv-1xh100/README.md): rejected measured
  iterations with sanitized reports, benchmark summaries, monitor summaries and job/config snapshots.
- [`runs/r13-iter5-mtp3-fp8-1xh100/`](runs/r13-iter5-mtp3-fp8-1xh100/README.md): unmeasured MTP-3
  startup attempt — `attempt-summary.json`, submitted spec/config, $0 spend, no fabricated report.
- [`../recipe/`](../recipe/README.md): published candidate recipe sources (r13 versions `8b32cd6f…`,
  `f085faaf…`, `9bd5c24b…`, `595ea56f…`, `57f245ff…`).

## Historical Loop — r8 (`qwen4-35b-a3b-128k-roofline90-r8`)

The task protocol was updated to **Roofline-90** (`rsi-cookbook.serving-protocol/v2`): the primary
gate `throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline `envloop-roofline` ideal
ceiling `198.2064` for a 2×H100 SXM bf16 batch-16 preset, with companion gates C16
`>= 2779.2501 tok/s`, TTFT p95 `<= 4.2017 s`, and C1 `>= 1044.3241 tok/s`. Loop
`qwen4-35b-a3b-128k-roofline90-r8` ran two measured iterations (`layer_inference_serving` v1 and v2)
on a 2×H100 TP2 FP8-KV MTP-2 deployment; both were recorded **reject** because the cold 128K-prefix
workload is prefill-bound (~30.4–31.9 TPS/$, ~31 s TTFT p95) and misses the Roofline-90 stretch gates.
Total loop spend was $7.047882 of $35.00 with 0 active GPU Jobs remaining.

- [`reports/r8-performance.md`](reports/r8-performance.md): historical r8 report — Roofline-90
  derivation, parameter/optimization diff, measured results for iterations 1 and 2 plus the historical
  full-eval reference, jobs, spend, cleanup, verdict and next steps.
- [`runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/`](runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md): r8 latest
  measured run report, frozen fast_probe summary, warmup record, validated job/config/protocol
  snapshots and the sanitized reference oracle deliverable (`report.json`).
- [`runs/iter1-2xh100-tp2-fp8-opt1/`](runs/iter1-2xh100-tp2-fp8-opt1/README.md): historical
  pre-Roofline-90 full 102-request evaluation retained for comparison (recipe `207e2f83...`).
- [`../recipe/`](../recipe/README.md): source of the published candidate recipe
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`.
