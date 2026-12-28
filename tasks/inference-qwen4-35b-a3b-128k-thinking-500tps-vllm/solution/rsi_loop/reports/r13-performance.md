# Qwen4-35B-A3B 128K Thinking Cold-Prefix — Profile-Driven Roofline-90 r13 Report

## Summary

RSI Loop `qwen4-35b-a3b-128k-roofline90-r13` (`loop_7ffdb3fb498348a38cefaf0538f22c24`, title
`真实 Profile 驱动优化 Qwen4-35B-A3B 128K vLLM 推理性价比吞吐`) optimizes `layer_inference_serving`
for `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` under the frozen Roofline-90
protocol `rsi-cookbook.serving-protocol/v2`. The loop started from the r12 best measured baseline
**39.4283 TPS/($/hr)** (`C16 = 614.29 tok/s`, `TTFT p95 = 27.41 s`, quality 5/5, long-context 16/16
on 2×H100) and targets the Roofline-90 acceptance **178.3858 TPS/($/hr)** (90% of the `198.2064`
ideal ceiling).

The loop ran **four measured iterations (all on 1×H100 TP1×DP1 contingency placement)** plus one
**unmeasured iteration 5 attempt that failed during startup at $0**. The best measured result inside
r13 is **iteration 1: 61.1168 TPS/($/hr)**, i.e. **+55.0% per-GPU-dollar efficiency vs the r12
baseline** but **34.3% of the Roofline-90 target**, on **one H100 instead of the frozen 2×H100_SXM
target** (total C16 476.10 tok/s vs 614.29 baseline; TTFT p95 38.65 s). Iterations 2–4 were rejected
regressions: MegaMoE MXFP4 (44.62), prefill CUDA graphs + chunk 8192 (29.19), and NVFP4 KV cache
(35.85). Iteration 5 (MTP-3) stopped before READY with no benchmark and $0 spend. The frozen
Roofline-90 gates were not met in any iteration; Stage 2 full evaluation was never reached.

**Loop spend: $14.846853 of $20.00** (remaining **$5.153147**), **0 active GPU Jobs**, all
Loop-owned Jobs terminal with cleanup confirmed. Loop iteration 5 remains active/unmeasured and loop
closure is blocked by an unresolved submission-ledger row that requires a personal project
administrator to reconcile (details in "Loop Closure Blocker" below).

## Roofline-90 Target Derivation (frozen before `rsi_new`)

Computed with `envloop-roofline --acceptance-basis` on `Qwen/Qwen4-35B-A3B` (bf16, 2×H100 SXM at
`$7.79/GPU-hr`, `$15.58/replica-hr`, workload `batch=16, prompt=96209, output=1390`, target ratio
0.90):

| Quantity | Value |
| --- | --- |
| Weights / KV cache / VRAM capacity | 68.8495 GB / 36.9855 GB / 160 GB (`fits_vram=true`) |
| Bottleneck | `memory_bandwidth` |
| Decode throughput bound | 3088.0557 tok/s total (1544.03 per GPU) |
| Ideal ceiling `R_ideal` | 198.2064 TPS/($/hr) |
| Roofline-90 acceptance | **178.3858 TPS/($/hr)** |
| Target aggregate throughput / per GPU | 2779.2501 tok/s / 1389.6251 tok/s |
| Prefill time bound / eval window bound | 3.7815 s / 10.9835 s |
| Decode step bound | 5.1813 ms |
| Batch-1 ideal ceiling / 90% target | 74.4775 / 67.0298 TPS/($/hr) |
| Trust levels | params/memory EXACT, decode bytes EXACT, ideal bounds BOUND, target BOUND |

Frozen hard gates: `throughput_per_gpu_dollar >= 178.3858`;
`aggregate_output_tps_c16_min >= 2779.2501`; `c16_stability_ratio in [0.90, 1.0]`;
`ttft_p95_sec <= 4.2017`; `c1_output_tps >= 1044.3241`; `quality_dev >= 0.85` with zero regression;
`long_context` 16/16; `cached_tokens == 0`; `cold_start_ready_sec <= 1200`.

## Hardware and Placement Disclosure

The frozen target is **2×H100_SXM** ($15.58/hr). During r13, repeated 2×H100 placements failed or
stalled before READY (`502502 REPLICA_SUBMIT_FAILED`, `502506 REPLICA_START_FAILED`, long scheduler
queue), and cost was billed from job creation. To stay within the $20 loop budget and complete
3–4 measured iterations, all measured iterations ran on **1×H100 80GB, TP1×DP1** (`gpus=1`,
$7.79/hr), which is inside the frozen `1 <= gpus <= 2` hardware envelope but is **not the 2× target**.
Per-GPU token rates and `throughput_per_gpu_dollar` are normalized per GPU; C16 total throughput and
TTFT reflect a single GPU. Results are labelled as **1×H100 contingency** and never presented as a
2×H100 baseline pass.

## Real Profile Time Breakdown (Iteration 1, requirement 1)

Captured with the envloop profile plugin + torch profiler (`torch_profiler_dump_cuda_time_total`,
94 functions wrapped) and recipe `/metrics` phase histograms on the unchanged r12-best engine
configuration (`max_num_batched_tokens=32768`, `max_num_seqs=64`, FP8 blockwise weights, FP8 KV,
Engram CPU offload, MTP-2, eager mode 0, `FULL_DECODE_ONLY` CUDA graphs), published as
observability-only recipe `8b32cd6fee64d37181df4389a99aac6202e333d52d3b775f63f4fa775e5c44b8`.
Full details: [`../runs/r13-iter1-profile-1xh100-fp8/profile-report.md`](../runs/r13-iter1-profile-1xh100-fp8/profile-report.md).

Workloads: **single request** 99,793 prompt / 64 generated tokens (client elapsed 3.7991 s, TTFT
3.5666 s); **C16 profile** 16 requests × 63,366–120,921 prompt tokens (total 1,522,381) with
`max_tokens=32` to isolate prefill (client wall 38.7221 s; uninstrumented frozen fast_probe C16 wall
48.7040 s with mean 1,449.25 completion tokens). Profiling inflates forward wall (4.73 s single,
70.13 s C16 vs 3.80 s / 38.72 s uninstrumented), so kernel shares and server phase ratios are the
evidence while throughput comes only from the separate uninstrumented Bench Job.

### 1. Component time breakdown

| Component | Single GPU kernel | Share | C16 GPU kernel | Share | C16 prefill share |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MoE** (router + experts + shared) | ~1,258.4 ms | **48.41%** | ~17,136.9 ms | **46.71%** | 46.72% (17.06 s) |
| **Full Attention** (QSA + indexer + paged) | ~626.5 ms | **24.10%** | ~9,414.2 ms | **25.66%** | 25.77% (9.41 s) |
| **GDN** (Gated DeltaNet) | ~370.4 ms | **14.25%** | ~6,446.1 ms | **17.57%** | 17.61% (6.43 s) |
| Other (combine/norm, nvjet, misc) | ~326.0 ms | 12.54% | ~3,423.0 ms | 9.33% | 9.16% (3.34 s) |
| **Engram** | ~17.9 ms | **0.69%** | ~267.8 ms | **0.73%** | 0.73% (0.27 s) |
| Total | 2,599.557 ms | 100% | 36,688.110 ms | 100% | 36,510.008 ms = 99.51% |

- **Prefill vs decode (GPU kernel)**: single request prefill 2,326.822 ms (**89.51%**) vs decode
  272.734 ms (10.49%); C16 prefill 36,510.008 ms (**99.51%**) vs decode 178.101 ms (0.49%). The
  uninstrumented fast_probe adds roughly ~10 s (~20% of 48.70 s wall) of decode tail beyond the
  32-token profile.
- **MoE inside C16 prefill (46.72%, ~17.06 s)**: `scale_1x128_kernel` 6,396.40 ms (3,854 calls),
  `deep_gemm` 1024×2048 2,399.25 ms + 2048×512 1,862.53 ms, `expandInputRowsKernel` 1,394.50 ms,
  `finalizeMoeRoutingKernel` 1,051.67 ms, router `_hc_up_gate_mix_triton_kernel` 2,035.63 ms; related
  `_hc_combine_norm_kernel` 2,297.90 ms (OTHER).
- **Full Attention inside C16 prefill (25.77%, ~9.41 s)**: `_qsa_sparse_paged_gqa_splitk_kernel`
  6,574.74 ms (990 calls, ~70% of Full Attention), indexer `_qsa_mqa_paged_prefill_kernel` 822.90 ms
  + `FilteredTopKUnifiedKernel` 803.35 ms = 1.63 s, remaining ~1.2 s other attention kernels.
- **GDN inside C16 prefill (17.61%, ~6.43 s)**: `cutlass_3x_gemm_fp8_blockwise` 2,723.92 ms (~42% of
  GDN), remainder chunk/core/gating kernels.
- **Engram CPU offload** is **not the bottleneck**: GPU kernels 17.953 ms single (0.69%) / 268.496 ms
  C16 (0.73%); C16 ENGRAM scope wall 976.676 ms, prefetch scope 50.949 ms; explicit H2D/D2H bytes and
  time attributed to Engram **0 bytes / 0.000 ms** (host gather + non-blocking per-plane copies stay
  outside attributed memcpy events); CPU runtime 132.071 ms, CPU sync wait **0.198 ms**, memcpy API
  12.256 ms; total trace CUDA memcpy 40.194 ms (0.10% of wall). Platform monitor PCIe RX mean
  2.23 MiB/s / max 36.5, TX mean 1.54 / max 12.07, NVLink 0. `cpu_offload=false` would move the
  ~20.5 GB FP8 Engram table to GPU memory while the 1×H100 service already peaks at 79,740 / 81,559
  MiB VRAM (**97.77%**), so it is infeasible on 1×H100 and could only be tested with 2×H100
  headroom.

### 2. Python scheduling / queueing vs prefill vs decode

| Server-side phase (recipe `/metrics`) | Single request | C16 (16 req, max_tokens=32) |
| --- | ---: | ---: |
| Queue wait mean | **0.08 ms** | **14,576.81 ms (14.58 s)** |
| Prefill mean | 2,436.81 ms (2.44 s) | 3,797.05 ms (3.80 s) |
| Decode mean | 233.17 ms | 8,795.15 ms (inflated by profiler) |
| Inference mean | 2,669.99 ms | 12,592.20 ms |
| TTFT mean | 2,477.13 ms | **18,824.57 ms (18.82 s)** |
| Client TTFT min / mean / p50 / p95 | 3.567 s | 4.858 / 20.3595 / 18.907 / **37.3589 s** |

- Single request: queue 0.0%, prefill **91.3%** of inference time, decode 8.7%.
- C16: queue wait **14.58 s = 77.4% of mean TTFT 18.82 s** and **50.0% of mean client elapsed
  29.16 s**; prefill 3.80 s = 20.2% of TTFT / 13.0% of elapsed; decode 8.80 s = 30.2% of elapsed
  (profiled 32-token). Queueing occurs because one 128K request chunk (`max_num_batched_tokens=32768`)
  occupies prefill compute for seconds while the other requests wait FCFS.
- **Python/CPU launch overhead (secondary hotspot)**: C16 prefill CPU runtime **26,100.158 ms**
  (launch 25,981.297 ms; 208,964 runtime events) and torch CPU op time **47,595.92 ms**, exceeding
  GPU prefill kernel time 36,510.008 ms over 188 eager prefill forwards (110,287 GPU kernel events).
  Decode already replays 269 CUDA graphs (485.82 ms). Prefill is fully eager (`compilation_config.mode=0`).
- **Platform monitor (iteration 1 job, 43 buckets × 30 s)**: SM util max 25.14% mean 1.46%; tensor
  core max 5.20%; DRAM max 10.83%; VRAM peak 79,740 MiB (97.77%); power max 258.98 W; CPU max
  22.64%; app scrapes prompt tok/s max 10,436.3, generation tok/s max 7.04, success 19, preemptions 0,
  prefix hits/queries 0. The coarse sampler covers the whole 21-min job (prefetch/load included), so
  component conclusions rely on the torch-profiler traces rather than SM% alone.

**First real hotspot: prefill compute, dominated by MoE (46.72% of C16 prefill, ~17.06 s), then Full
Attention/QSA (25.77%, 9.41 s) and GDN (17.61%, 6.43 s); secondary hotspot: eager prefill
Python/launch overhead (25.98 s CPU launch, 208,964 events) and FCFS queue wait (77.4% of mean
TTFT). Engram CPU offload is <1% and not a bottleneck.**

## Iteration Changes and Targeted Profile Segments

| Iter | Candidate recipe (immutable version URI) | Change vs baseline/previous | Targeted profile segment | Outcome |
| --- | --- | --- | --- | --- |
| 1 | `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@8b32cd6fee64d37181df4389a99aac6202e333d52d3b775f63f4fa775e5c44b8` (commit `4e3f3d7b`) | Baseline r12 engine args (`max_num_batched_tokens=32768`, MTP-2, FP8 KV, Engram CPU offload, mode 0, `FULL_DECODE_ONLY`); `enable_profiler: false -> true` observability only; `gpus: 2 -> 1`, `tensor_parallel_size: 2 -> 1` contingency | Profile all components first; no tuning | **61.1168**, best measured (1×H100); cold start 2080.16 s FAIL (936 s queue); `inconclusive` |
| 2 | `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@f085faaf33ea9a94df0aba330fc9da86bf10112be1063e158428ce71711ba320` (commit `45787d55`) | `moe_backend: flashinfer_cutlass -> deep_gemm_mega_moe`; `enable_expert_parallel: false -> true`; `quantization_config.moe: unset -> mxfp4`; `enable_profiler: true -> false` | MoE 46.72% C16 prefill hotspot (routed expert grouped GEMM) | **44.6181** (-27.0% vs iter1); C16 347.57; TTFT 53.04 s; LC **15/16 FAIL**; `reject` |
| 3 | `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@9bd5c24b6bf9a3db4615a7fad92aad0b5df6d291ff378197065d53133dec5de6` (commit `d3cfac2d`) | `compilation_config.cudagraph_mode: FULL_DECODE_ONLY -> FULL_AND_PIECEWISE`; `max_prefill_cudagraph_capture_tokens: unset -> 8192`; `max_num_batched_tokens: 32768 -> 8192`; revert MegaMoE/MXFP4 (`moe_backend -> flashinfer_cutlass`, `enable_expert_parallel -> false`, `quantization_config.moe -> unset`) | Eager prefill Python/launch 25.98 s CPU + queue wait 77.4% TTFT; coupled downward chunk probe | **29.1935** (-52.2% vs iter1); C16 227.42; TTFT 87.50 s; LC 16/16; `reject` |
| 4 | `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@595ea56fad1f6fb61b643cd546d03daf587a9ae421f7b56e8e06e0a076f00d06` (commit `b9d73afd`) | `kv_cache_dtype: fp8 -> nvfp4` (official Qwen4 Hopper override; indexer stays fp8); revert iter3 (`max_num_batched_tokens: 8192 -> 32768`, `cudagraph_mode -> FULL_DECODE_ONLY`, capture token unset) | Full Attention/QSA 25.77% prefill hotspot (KV reads) and KV capacity | **35.8461** (-41.35% vs iter1); C16 279.24; TTFT 62.19 s; LC 16/16; startup confirmed nvfp4 KV 30.71 GiB / 3,712,614 tokens; `reject` |
| 5 | `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@57f245ff554ae35e914d646649a5829b185ba1afd815549740705cfcd1eb5985` (commit `785adc99`) | `speculative_config.num_speculative_tokens: 2 -> 3` (official MTP-3 recipe) on restored FP8 KV baseline (`kv_cache_dtype: nvfp4 -> fp8`) | Decode tail / MTP draft depth on restored baseline | **Unmeasured** — stopped before READY; $0; no bench or monitor metrics; startup `502506 REPLICA_START_FAILED`; `abort_iteration` blocked by unresolved ledger row |

Additional exploration findings from the requirements:
- **`max_num_batched_tokens` downward probe**: iteration 3 coupled `32768 -> 8192` with prefill graph
  capture; the combination regressed 52.2% (C16 227.42, TTFT 87.50 s, KV usage 0.939), so the
  downward chunk probe did not help on 1×H100 and remains confounded with graph capture. Baseline
  r12 `32768 -> 131072` had already shown no gain (r8), and iteration 1's profile shows prefill
  queueing arises from one 128K request occupying chunked prefill, not chunk size alone.
- **`torch.compile`**: engines are in `compilation_config.mode=0` (eager). Iteration 3 enabled
  `FULL_AND_PIECEWISE` + prefill capture 8192, but Qwen4's breakable-CUDA-graph path forces
  `CompilationMode.NONE` at runtime (confirmed in startup log: `mode NONE`,
  `use_breakable_cudagraph=true`, `FULL_AND_PIECEWISE`, prefill capture up to 8192, decode graph
  request sizes 1..64, "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1"). End-to-end result was a
  decisive regression.
- **`engram_config.cpu_offload`**: profiler measured Engram GPU kernels at 0.69–0.73% and explicit
  H2D/D2H copies 0 bytes / 0 ms, sync wait 0.198 ms, PCIe far below saturation; disabling offload is
  infeasible on 1×H100 (VRAM peak 97.77%), so `cpu_offload=true` is not the 128K bottleneck and was
  kept.
- **NVFP4 KV** (official Qwen4 Hopper setting) was accepted by the engine and selected
  `QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4]` for all QSA layers (3,712,614 tokens / 30.71 GiB /
  2,266 blocks / 28.32× concurrency at 131072), but was 41.35% slower than FP8 KV end-to-end.

## Measured Results vs r12 Baseline and Gates (frozen fast_probe, 23 requests)

| Metric | r12 baseline (2×H100) | r13 Iter 1 (1×) | r13 Iter 2 (1×) | r13 Iter 3 (1×) | r13 Iter 4 (1×) | r13 Iter 5 | Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `throughput_per_gpu_dollar` | **39.4283** | **61.1168** | 44.6181 | 29.1935 | 35.8461 | unmeasured | `>= 178.3858` |
| Delta vs 39.4283 | — | **+55.0%** | +13.2% | -26.0% | -9.1% | — | — |
| Delta vs Iter 1 | +55.0% | — | -27.0% | -52.2% | -41.3% | — | — |
| `aggregate_output_tps_c16_min` | 614.29 | 476.1001 | 347.5748 | 227.4177 | 279.2409 | unmeasured | `>= 2779.2501` |
| `c16_wall_sec` | — | 48.7040 | 66.1383 | 95.8413 | 75.9953 | — | — |
| `c16_stability_ratio` | — | 1.0 (1 rep) | 1.0 | 1.0 | 1.0 | — | in `[0.90, 1.0]` |
| `ttft_p95_sec` | 27.41 | 38.6510 | 53.0418 | 87.4962 | 62.1924 | unmeasured | `<= 4.2017` |
| `c1_output_tps` | — | not in Stage 1 | not in Stage 1 | not in Stage 1 | not in Stage 1 | — | `>= 1044.3241` |
| `quality_dev` | 5/5 | 5/5 (1.0) | 5/5 (1.0) | 5/5 (1.0) | 5/5 (1.0) | — | `>= 0.85` |
| Long-context exact / stop / reasoning / nonempty | 16/16 | **16/16 all** | **15/16 FAIL** (16/16 reasoning/nonempty) | 16/16 all | 16/16 all | — | 16/16 all |
| Long-context prompt range | — | 65,769–123,233 | 65,981–123,498 | 65,887–123,326 | 65,961–123,338 | — | — |
| Mean completion tokens C16 | — | 1,449.25 | 1,436.75 | 1,362.25 | 1,326.3125 | — | — |
| `cached_tokens` / unreported | 0 / — | 0 / 21 | 0 / 21 | 0 / 21 | 0 / 21 | — | `== 0` |
| Unique nonces / prompt SHA-256 | true / true | true / true | true / true | true / true | true / true | — | true |
| `cold_start_ready_sec` | — | **2080.16 FAIL** (queue 936 s) | 631.19 PASS | 927.46 PASS | 565.85 PASS | stopped before READY | `<= 1200` |
| `gates_passed` | false | false | false | false | false | — | true |

Stage 1 promotion bar `max(best_c16_min × 1.10, 2779.2501) = 2779.2501` was missed by every
iteration, so Stage 2 (102 requests, C1/C4, 3-rep C16, 20-item quality) was skipped per the frozen
funnel. Consequently `c1_output_tps` is unverified for all r13 runs, and zero-regression vs a
same-eval baseline is unverified. Best r13 result 61.1168 is **+55.0% vs r12 baseline** but
**-22.5% total C16 throughput** because it used 1 GPU instead of 2, and reaches **34.3%** of the
178.3858 Roofline-90 target.

### Platform monitor metrics per measured iteration (30 s buckets)

| Iter | Job | Series/buckets | SM util max | Tensor core max | DRAM max | VRAM peak / total | Power max | PCIe RX max | Key app/runtime values |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `job_01MAY8BDCG4DZGRQ1T9A9NT3FY` | 43 compute buckets, 6 app scrapes, request_metrics_available=false | 25.14% | 5.20% | 10.83% | 79,740 / 81,559 MiB (97.77%) | 258.98 W | 36.50 MiB/s | prompt tok/s max 10,436.34; gen tok/s max 7.04; success 19; preemptions 0; prefix hits/queries 0 |
| 2 | `job_01MAYF2SSTQXHF3D4H0Y5S11M4` | 69 series, 27 buckets, request_metrics_available=false | 97.276% | 22.959% | 48.282% | 76,900.56 / 81,559 MiB (94.29%) | 348.50 W | 1,299.12 MiB/s | success 23; queue p99 49.4 s; prefill p99 9.925 s; decode p99 59.4 s; prefix hits 0 |
| 3 | `job_01MAYHAD2DC9X4JGTXND2FNHNR` | 69 series, 40 buckets, request_metrics_available=false | 91.797% | 19.178% | 49.563% | 61,007 / 65,247 MiB (93.50%) | 547.01 W | 6,469.19 MiB/s | prompt tok/s max 18,020.23; gen tok/s max 599.26; prompt tokens 1,681,805; gen tokens 24,965; success 23; KV usage max 0.939; running 13 vs waiting 14; queue p99 0.297 s; prefill p99 4.975 s; TTFT p99 79.6 s; preemptions 0; prefix hits 0; SpecDecoding acceptance ~2.38–2.71, draft acceptance 69–85% |
| 4 | `job_01MAYNXQGCBJNQTC2WHBQFR8S9` | 69 series, 27 buckets, request_metrics_available=false | 96.537% (9 nonzero, mean 31.38) | 19.268% | 50.244% | 77,034.56 / 81,559 MiB (94.45%) | 345.58 W | 40.06 MiB/s | KV usage max 0.4517 (3 nonzero); prompt tokens 1,682,406; gen tokens 23,585; success 23; gen tok/s max 361.75; TTFT p99 79.6 s (incomplete series); preemptions 0; prefix hits/queries 0 |
| 5 | `job_01MAYRK0VGND5B8VMM4GAX208A` | none collected (stopped before READY) | — | — | — | — | — | — | no server running; startup logs only |

`request_metrics_available=false` in all monitor payloads; app-scrape series are incomplete and are
not used as primary throughput evidence. Primary evidence is the independent frozen Bench Job.

## Jobs, Assets, Budget & Cleanup

| Iter | Resource | ID / Pinned URI | Status / Cleanup | Spend |
| --- | --- | --- | --- | ---: |
| 1 | Inference (profile) | `job_01MAY8BDCG4DZGRQ1T9A9NT3FY` | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active 0 / ready 0; 2541 billable s | $5.498903 |
| 1 | Bench fast_probe | `job_01MAYAJ8ZK3NQFX6CMFWTKJXG` (`trial_01MAYAJATQ607QDBXA479CBTR3`) | `completed`, cleanup confirmed | $0.013600 |
| 1 | Earlier 2×H100 placement attempt(s) | failed/stalled before READY and stopped | terminal, released | ~$2.5489 |
| 2 | Inference | `job_01MAYF2SSTQXHF3D4H0Y5S11M4` (`trial_01MAYF2WXRVW362J4PX9JHEYS0`) | `cancelled`, `DELETED`, cleanup confirmed, active 0 / ready 0 | $1.950802 |
| 2 | Bench fast_probe | `job_01MAYFRVAXFG7KKV558KRHAWBF` (`trial_01MAYFRX98ZBBP22NE2BYYHG8F`) | `completed` | $0.019867 |
| 3 | Inference | `job_01MAYHAD2DC9X4JGTXND2FNHNR` | `cancelled`, `DELETED`, cleanup confirmed, active 0 / ready 0 | $2.795212 |
| 3 | Bench fast_probe | `job_01MAYJARH9DNJ9SV6TJ68ZXAJC` (`trial_01MAYJATG73JWXVHEYWFQ6JJPP`) | `completed` | $0.025467 |
| 4 | Failed first attempt (allowlist bug) | `job_01MAYMQQFVS50TXZBX15SV4NRS` | `failed` 5 s, stopped before requeue, `cancelled`/`DELETED`, cleanup confirmed | $0.000000 |
| 4 | Inference | `job_01MAYNXQGCBJNQTC2WHBQFR8S9` (`trial_01MAYPJ4XB8KNYYEH0XR3MDVF8`) | `cancelled`, `DELETED`, cleanup confirmed, active 0 / ready 0; 911 billable s; finished 16:13:23Z | $1.972235 |
| 4 | Bench fast_probe | `job_01MAYPJ1ZB6JSJP9GNJ9TFG6G9` | `completed` (16:11:17Z), cleanup confirmed | $0.021867 |
| 5 | Inference (MTP-3) | `job_01MAYRK0VGND5B8VMM4GAX208A` (`trial_01MAYRK41WQPFGKB6W7WA31N0J`) | `cancelled`, `DELETED` 17:09:27Z, cleanup confirmed, active 0 / ready 0; `502506 REPLICA_START_FAILED`; stopped before READY at 17:06:30Z | $0.000000 |
| — | Recipes | `8b32cd6f…` (i1), `f085faaf…` (i2), `9bd5c24b…` (i3), `595ea56f…` (i4), `57f245ff…` (i5), bench `cb3832c1…` | immutable | — |

Spend: iteration 1 **$8.061403** (inference $5.498903 + bench $0.0136 + earlier 2×H100 placement
attempt ≈$2.5489; exceeded the $7 iteration cap because billing started at creation including
936.3 s queue wait plus 1143.9 s startup),
iteration 2 **$1.970669**, iteration 3 **$2.820679**, iteration 4 **$1.994102**, iteration 5
**$0.000000**; **loop cumulative $14.846853 of $20.00**, remaining **$5.153147**. Iteration 4's
`el limit get` at 16:16:07Z showed project available $21.247397, reserved $0.00, spent $198.752603,
gpus_in_use 0, active_jobs 0.

Cleanup: every Inference Job started by r13 was stopped immediately after its last dependent
evaluation saved outputs (or before READY in iteration 5); all are terminal `cancelled`/`DELETED`
with `cleanup_confirmed=true`, replicas active 0 / ready 0 and allocation released. The loop
reconciliation scan (`rec_78321b83854b4e4a92a52fd10d733729`) checked all **45 known Jobs** and
reported release **verified** for every one. No Bench Job remains active. Final `el limit get`
confirmation is in the PR/summary.

Iteration 2 evidence note: its Inference Job cost is `$1.950802` and the Trial artifact bucket
for the bench job is in the frozen Bench Job result; iterations 1, 3, 4 include sanitized `report.json`,
`benchmark-summary.json`, `monitor-summary.json`, job specs, `recipe-config.json`, `probe-chat.json`,
`protocol.json` under `../runs/r13-iter*/`.

## Iteration 5 Unmeasured Startup Attempt

- Planned single variable: `speculative_config.num_speculative_tokens: 2 -> 3` (official Qwen4 MTP-3
  recipe) on the restored FP8 KV baseline (`kv_cache_dtype: nvfp4 -> fp8`), candidate recipe
  `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@57f245ff554ae35e914d646649a5829b185ba1afd815549740705cfcd1eb5985`
  (commit `785adc99049b2b481cb4ace7acf64c471d25bb7d`).
- Inference job `job_01MAYRK0VGND5B8VMM4GAX208A` submitted 16:43:55Z (`request_id
  r13-i5-mtp3-1x-a-1`), `REPLICA_REQUESTED` 16:44:06Z, scheduled 16:57:23Z (~13.5 min queue), then
  Xet model prefetch progressed 2 shards/7.68 GB at 240 s, 10/38.40 GB at 480 s, 15/55.48 GB at
  540–570 s (30 shards) without reaching READY.
- Stopped at 17:06:30Z to protect the $20 budget; terminal `cancelled`/`DELETED` at 17:09:27Z,
  `cleanup_confirmed=true`, active 0 / ready 0, allocation released, platform failure code `502506
  REPLICA_START_FAILED` (phase provisioning), **cost $0.00** (`complete=true`).
- **No Bench Job, no monitor metrics, no measured `throughput_per_gpu_dollar`, quality,
  long-context or cold-start result exists.** No fabricated `report.json` or `benchmark-summary.json`
  is produced; only `attempt-summary.json`, `inference.job.json`, `recipe-config.json` and `README.md`
  are recorded under `../runs/r13-iter5-mtp3-fp8-1xh100/`.

## Loop Closure Blocker (Iteration 5 & Loop State)

- The Iteration 5 submission ledger row is an unresolved paid submission with
  `submission_receipt complete=false` and **no protected `submission_acceptance`** (the submission
  invocation was not verified at call time). `abort_iteration` refuses while an unverified paid
  resource exists, and `cleanup_ack` cannot clear it.
- Public `el loop reconcile` with an `operator_attested` historical exception was refused with HTTP
  403 `RSI_RECONCILIATION_FORBIDDEN: This operation requires training.run. Historical exceptions
  require a personal project administrator.` The workspace API credential is a project service
  account without personal-admin attestation rights.
- A read-only reconciliation scan (`rec_78321b83854b4e4a92a52fd10d733729`, digest
  `3dea1a14e1accb131d45ebc051e87bcfe60e48f785e212ffc113887959421d8e`) found **15 unresolved historical
  submission rows** (14 from iteration 1 mixed/compound/heredoc invocations plus iteration 5 line
  180), with **all 45 known Jobs release-verified** and zero release blockers. `job_link` requires an
  effective `submission_acceptance` for the original `submission_id` (none exists); `not_created` is
  always rejected; `operator_attested`/`release_attestations` require a personal project
  administrator. No ledger file was edited or spoofed.
- Result: local iteration 5 remains active/unmeasured and the public Loop cannot be closed via
  service-account tools until a **personal project administrator** applies an `operator_attested`
  reconciliation exception (with reason and evidence) or the platform recovers the missing
  submission acceptance. All GPU Jobs are terminal and released regardless; the unresolved rows are
  administrative, not live resources. Runtime-generated `report.html`/`workflow.json` artifacts were
  produced for iterations 1–4; iteration 5 has no closed-iteration artifacts yet.

## Verdict & Next Steps

- **Loop best (r13): 61.1168 TPS/($/hr) on 1×H100** (iteration 1; +55.0% vs r12 baseline 39.4283,
  34.3% of Roofline-90 target). Iterations 2–4 rejected regressions; iteration 5 unmeasured ($0,
  startup failure). **Acceptance 178.3858 not met**; Roofline-90 gates remain unmet and Stage 2
  full evaluation was not run.
- **Why Roofline-90 is far away on this workload**: the frozen cold-prefix benchmark sends 16
  concurrent 64K–123K uncached prompts (~1.5M prompt tokens). Profiling shows 99.51% of C16 GPU
  kernel time is prefill (MoE 46.7%, Full Attention 25.8%, GDN 17.6%), while the Roofline-90 basis
  models a decode-bound batch-16 preset (prefill bound 3.78 s -> TTFT gate 4.20 s). The workload is
  prefill-bound; on 1×H100 the best iteration reaches 476 tok/s C16 vs the 2779.25 gate, with
  queue wait alone 77.4% of mean TTFT under FCFS chunked prefill. Engram CPU offload is not the
  bottleneck (<1%).
- **Recommended next work if resumed with a 2×H100 placement and fresh budget**: keep the FP8 KV
  baseline (61.1 TPS/$ best), re-profile on a true 2×H100 node to see whether TP/DP split changes
  MoE/Full Attention/GDN proportions, test MTP-3 (iteration 5 recipe remains published) and
  `max_num_batched_tokens`/scheduling variants in isolation on that node, and investigate Qwen4
  breakable prefill graphs with `VLLM_USE_BREAKABLE_CUDAGRAPH=0` plus real `torch.compile` modes
  rather than coupling them with a chunk change. Reaching 178.3858 likely requires workload/protocol
  relaxation or different hardware, which the frozen protocol forbids.
- **What remains unverified**: iteration 5 (no measurement), all Stage 2 metrics (C1/C4, 3-rep C16
  stability, 20-item quality_dev, zero regression vs same-eval baseline), true 2×H100_SXM numbers
  in r13 (never available), `request_metrics_available=false` on platform monitor app series
  (primary throughput from independent frozen Bench Jobs), platform upload ACK for runtime
  `report.html`/`workflow.json` artifacts (local generation confirmed for iterations 1–4; file
  upload ACK not observed), and iteration-5/loop closure pending personal-admin reconciliation.

## Sources

- Task contract and frozen protocol: `instruction.md`, `environment/protocol.json`, frozen Bench
  recipe `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`.
- Roofline acceptance basis: `envloop-roofline --acceptance-basis` (2×H100 SXM bf16, batch-16
  preset `prompt=96209 output=1390`, `$7.79/GPU-hr`, target ratio 0.90); frozen copy in
  `environment/protocol.json`.
- Official Qwen4 vLLM recipe: <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B> — nightly vLLM
  ≥0.36.0, `qwen4` parser/tokenizer, `indexer_kv_dtype=fp8`, MTP `index_share_for_mtp_iteration`
  and MTP-3 example, FP8 KV, Engram CPU offload, autotune note.
- Qwen4 model card: <https://huggingface.co/Qwen/Qwen4-35B-A3B> — 35B total / 3B active hybrid
  Gated DeltaNet + sparse attention, 1-layer MTP, thinking mode.
- Qwen4 technical report: <https://arxiv.org/abs/2612.17856> — MTP depth trade-offs, NVFP4 prefill
  slower than FP8 on Hopper, Engram host table size.
- vLLM optimization docs: <https://docs.vllm.ai/en/latest/configuration/optimization.html> —
  chunked prefill, CUDA graphs, compile trade-offs.
- Reference baseline: r12 best run (2×H100 TP1×DP2 `c72adc18`, 39.4283 TPS/($/hr)); recorded in
  prior r8/r12 reports in this directory.
