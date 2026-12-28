# r13 Iteration 1 — Real Profiling Time Breakdown (Qwen4-35B-A3B 128K, vLLM)

> **Hardware contingency disclosure**: The frozen target is `2× H100_SXM` ($15.58/hr), but repeated `2× H100` placements in this environment failed or stalled before READY (`502502 REPLICA_SUBMIT_FAILED`, `502506 REPLICA_START_FAILED`, long queue). The profiled and benchmarked service in this iteration therefore ran on **1× H100 80GB (TP1×DP1, `gpus=1`, `$7.79/hr`)** with the **same recipe engine arguments as r12 best `c72adc18`** (`max_num_batched_tokens=32768`, `max_num_seqs=64`, FP8 blockwise weights, FP8 KV, Engram CPU offload, MTP 2, eager compile mode 0, `FULL_DECODE_ONLY` CUDA graphs), plus an observability-only profiler plugin/control endpoint published as recipe `8b32cd6f…` (`enable_profiler=true`).
> Per-GPU token rates are comparable (`tok/s/GPU`), but the per-replica wall time and total C16 throughput reflect **one GPU**, not two. Results are labelled as 1×H100 contingency measurements and are not presented as a 2×H100 baseline pass.

## 1. Service, workload and instrumentation

| Item | Value |
|---|---|
| Model | `Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` |
| Engine image | `ghcr.io/envloop/envhub-train-infer:py3.14-torch2.14.0-cu13.2-vllm0.36.0rc1.dev217-trl1.18.0-swift4.7.0.dev0-qwen4-20261217-beta1@sha256:4179e228a9da05ba2d40a332d117df3a16f38e8692124dcea7d553eb866d2b6c` |
| vLLM | `0.36.0rc1.dev217+g124544149` (upstream `8cd4b9d1f3ca63b9f33278d9d1c36b20ec389d2e`), torch `2.14.0+cu132`, CUDA `13.2`, Python `3.14.11` |
| GPU | NVIDIA H100 80GB HBM3, total 85,017,493,504 bytes, 81,559 MiB reported; single replica |
| Serving recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@8b32cd6fee64d37181df4389a99aac6202e333d52d3b775f63f4fa775e5c44b8` (recipe commit `4e3f3d7b14a7cbb75cecb511c4e8c31cb3bf86ac`; observability-only wrapper around baseline engine args) |
| Inference job | `job_01MAY8BDCG4DZGRQ1T9A9NT3FY` (model alias `.../cookbook-qwen4-35b-a3b-128k-roofline90-r13-i1-profile-1x-v`), created 12:00:09Z, scheduled 12:15:45Z, READY 12:34:49Z, DELETED 12:44:12Z, cost **$5.4989** |
| Bench job | `job_01MAYAJ8ZXK3NQFX6CMFWTKJXG` (`fast_probe`, frozen bench recipe `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314`, runner `envloop/bash@ea5ba0c6d840267c82c06dbf0111a6a6a6c405a7`), cost **$0.0136** |
| Profile traces | torch profiler (CPU + CUDA, gzip, `torch_profiler_dump_cuda_time_total=True`) via `POST /profile/start` → workload → `/profile/stop` → `/profile/report`; 94 functions wrapped (GDN, Full Attention/QSA/indexer, MoE router/experts, Engram, CUDAGraph replay), `errors=[]` |
| Profile data | `work/probe-v/profile_report_single.json` (65,860 B), `work/probe-v/profile_report_c16.json` (65,526 B), analyzed by `work/probe-v/profile_analysis.json` / `profile_analysis_stdout.txt` |
| Workloads | single request: 99,793 prompt tokens, 64 output tokens, client elapsed 3.7991 s, TTFT 3.5666 s; C16: 16 requests, prompts 63,366–120,921 tokens (total 1,522,381), `max_tokens=32` (512 output tokens) to isolate prefill, profiled client wall 38.7221 s; uninstrumented frozen `fast_probe` C16: 16 requests, mean completion 1,449.25 tokens, wall 48.7040 s, aggregate output 476.1001 tok/s |

Method notes:
- Component attribution uses GPU kernel durations grouped by the envloop profile plugin's scope tags (`ENVLOOP::GDN*`, `ATTN*`, `MOE*`, `ENGRAM*`), with `OTHER` for kernels outside all scopes (e.g. `_hc_combine_norm_kernel`, `nvjet`). Scopes are attached to torch/CUDA operations; a kernel is assigned to its enclosing scope.
- Server-side phase timing comes from the recipe middleware's `/metrics` window histograms derived from vLLM request metrics (`queue_time`, `prefill_time`, `decode_time`, `inference_time`, `TTFT`, inter-token latency), windowed around the single and C16 probes.
- Platform GPU/monitor metrics come from `GET /v1/jobs/<job>/monitor/metrics?bucket_seconds=30` (raw platform monitor payload summarized in `work/probe-v/monitor_summary.json`, 43 compute buckets ~21.5 min and 6 app-metric scrapes).
- Profiling adds overhead: instrumented forward wall is 4.731 s (single) and 70.127 s (C16 prefill) vs uninstrumented client wall 3.799 s / 38.722 s. Absolute profiled wall times are therefore upper bounds; **kernel-duration shares and server phase ratios are the primary evidence**, and throughput claims come only from the separate uninstrumented frozen bench Job.

## 2. Time breakdown by required component

### 2.1 Single request (99,793 prompt tokens, 64 generated tokens)

Client: elapsed **3.7991 s**, TTFT **3.5666 s**, 28 stream chunks, finish_reason `length`, reasoning 64 tokens.
Trace: GPU kernel **2,599.557 ms**, CUDA memcpy **3.770 ms**, scope errors `[]`.

**Whole-request GPU kernel composition**

| Component | GPU kernel time | Share of GPU kernel |
|---|---:|---:|
| **MoE** (router + experts + shared) | ~1,258.4 ms | **48.41%** |
| **Full Attention** (QSA + indexer + paged/impl) | ~626.5 ms | **24.10%** |
| **GDN** (Gated DeltaNet linear attention) | ~370.4 ms | **14.25%** |
| Other (combine/norm, nvjet, misc) | ~326.0 ms | 12.54% |
| **Engram** | ~17.9 ms | **0.69%** |
| Total | 2,599.557 ms | 100% |

**Phase split (prefill vs decode), GPU kernel time**

| Component | Prefill (2,326.822 ms, 89.51%) | Decode (272.734 ms, 10.49%) |
|---|---:|---:|
| MoE | ~1,127.8 ms — **48.47%** | ~130.6 ms — **47.88%** |
| Full Attention | ~615.4 ms — **26.45%** | ~11.2 ms — **4.11%** |
| GDN | ~347.4 ms — **14.93%** | ~23.1 ms — **8.47%** |
| Other | ~218.7 ms — 9.40% | ~107.4 ms — **39.37%** |
| Engram | ~17.4 ms — 0.75% | ~0.5 ms — 0.18% |

Prefill accounts for **89.5%** of single-request GPU kernel time; decode accounts for 10.5%.

**Top single-request prefill kernels** (ms, call count)
- `FULL_ATTN/ATTN_IMPL` `_qsa_sparse_paged_gqa_splitk_kernel`: 433.16 ms ×44
- `MOE/MOE_EXPERTS` `scale_1x128_kernel` (FP8 blockscale grouped GEMM): 419.19 ms ×328
- `GDN/GDN_CORE` `cutlass_3x_gemm_fp8_blockwise`: 178.85 ms ×368
- `MOE/MOE_EXPERTS` `deep_gemm::fp8_gemm_kernel<1024,2048,...>`: 162.17 ms ×164
- `OTHER` `_hc_combine_norm_kernel`: 150.51 ms ×328
- `MOE/MOE_ROUTER` `_hc_up_gate_mix_triton_kernel`: 133.99 ms ×336
- `MOE/MOE_EXPERTS` `deep_gemm::fp8_gemm_kernel<2048,512,...>`: 126.06 ms ×164
- `MOE/MOE_EXPERTS` `expandInputRowsKernel`: 90.93 ms ×164
- `MOE/MOE_EXPERTS` `finalizeMoeRoutingKernel`: 68.95 ms ×164
- `FULL_ATTN/ATTN_INDEXER` `FilteredTopKUnifiedKernel`: 52.04 ms ×143
- `FULL_ATTN/ATTN_INDEXER` `_qsa_mqa_paged_prefill_kernel`: 51.83 ms ×154
- `OTHER` `nvjet_sm90_tst_272x128_...`: 51.13 ms ×246

### 2.2 C16 concurrency (16 requests × ~63K–121K prompt tokens, max_tokens=32)

Client: wall **38.7221 s**, 16/16 HTTP 200, no errors; prompt tokens total 1,522,381; completion tokens total 512 (32 per request).
Trace: GPU kernel **36,688.110 ms**, CUDA memcpy **40.194 ms**, scope errors `[]`.

**Whole-window GPU kernel composition**

| Component | GPU kernel time | Share of GPU kernel |
|---|---:|---:|
| **MoE** (router + experts + shared) | ~17,136.9 ms | **46.71%** |
| **Full Attention** (QSA + indexer + paged/impl) | ~9,414.2 ms | **25.66%** |
| **GDN** (Gated DeltaNet linear attention) | ~6,446.1 ms | **17.57%** |
| Other (combine/norm, nvjet, misc) | ~3,423.0 ms | 9.33% |
| **Engram** | ~267.8 ms | **0.73%** |
| Total | 36,688.110 ms | 100% |

**Phase split, GPU kernel time**

| Component | Prefill (36,510.008 ms, **99.51%**) | Decode (178.101 ms, 0.49%) |
|---|---:|---:|
| MoE | ~17,057.5 ms — **46.72%** | ~78.7 ms — **44.21%** |
| Full Attention | ~9,408.6 ms — **25.77%** | ~8.6 ms — 4.80% |
| GDN | ~6,429.4 ms — **17.61%** | ~14.9 ms — 8.34% |
| Other | ~3,344.3 ms — 9.16% | ~75.7 ms — **42.50%** |
| Engram | ~266.5 ms — 0.73% | ~0.3 ms — 0.15% |

Because the profiled C16 run used `max_tokens=32`, **99.51% of GPU kernel time is prefill**. In the uninstrumented frozen fast_probe with the same service (mean completion 1,449.25 tokens/request, 23,188 output tokens), C16 wall is 48.704 s, i.e. the decode tail beyond the prefill window adds roughly ~10 s (~20% of wall) and is already served through `FULL_DECODE_ONLY` CUDA graphs.

**Top C16 prefill kernels** (ms, call count)
- `FULL_ATTN/ATTN_IMPL` `_qsa_sparse_paged_gqa_splitk_kernel`: **6,574.74 ms** ×990
- `MOE/MOE_EXPERTS` `scale_1x128_kernel`: **6,396.40 ms** ×3,854
- `GDN/GDN_CORE` `cutlass_3x_gemm_fp8_blockwise`: **2,723.92 ms** ×4,324
- `MOE/MOE_EXPERTS` `deep_gemm::fp8_gemm_kernel<1024,2048,...>`: **2,399.25 ms** ×1,927
- `OTHER` `_hc_combine_norm_kernel`: **2,297.90 ms** ×3,854
- `MOE/MOE_ROUTER` `_hc_up_gate_mix_triton_kernel`: **2,035.63 ms** ×3,948
- `MOE/MOE_EXPERTS` `deep_gemm::fp8_gemm_kernel<2048,512,...>`: **1,862.53 ms** ×1,927
- `MOE/MOE_EXPERTS` `expandInputRowsKernel`: **1,394.50 ms** ×1,927
- `MOE/MOE_EXPERTS` `finalizeMoeRoutingKernel`: **1,051.67 ms** ×1,927
- `FULL_ATTN/ATTN_INDEXER` `_qsa_mqa_paged_prefill_kernel`: 822.90 ms ×3,806
- `FULL_ATTN/ATTN_INDEXER` `FilteredTopKUnifiedKernel`: 803.35 ms ×3,795
- `OTHER` `nvjet_sm90_tst_272x128_...`: 794.73 ms ×3,854

**Inside MoE (C16 prefill, 46.72% of prefill GPU kernel ≈ 17.06 s):**
- Routed/shared expert grouped-GEMM and dispatch/combine: `scale_1x128_kernel` 6.40 s + two `deep_gemm` GEMMs 2.40 s + 1.86 s = **10.66 s**; `expandInputRowsKernel` 1.39 s + `finalizeMoeRoutingKernel` 1.05 s = **2.45 s**; plus shared-expert/other expert kernels.
- Router / gate mixing: `_hc_up_gate_mix_triton_kernel` **2.04 s** (3,948 calls).
- Related combine/norm kernel outside the MoE scope: `_hc_combine_norm_kernel` **2.30 s** (OTHER).
- MoE is the single largest prefill component in both single (48.47%) and C16 (46.72%).

**Inside Full Attention (C16 prefill, 25.77% ≈ 9.41 s):**
- QSA sparse paged GQA split-k kernel **6.57 s** (~70% of Full Attention).
- Indexer `_qsa_mqa_paged_prefill_kernel` 0.82 s + `FilteredTopKUnifiedKernel` 0.80 s = **1.63 s**.
- Remaining ~1.2 s in other attention/paged/impl kernels.

**Inside GDN (C16 prefill, 17.61% ≈ 6.43 s):**
- `cutlass_3x_gemm_fp8_blockwise` **2.72 s** (~42% of GDN), remainder in GDN chunk/core kernels (gating, conv/scan, elementwise).

### 2.3 Engram CPU offload (H2D/D2H copy and sync wait)

The `engram_config.cpu_offload=true` path uses `Qwen4ExpPLEHostStagedEmbedding` (vLLM `qwen4_exp/nvidia/host_staged_embedding.py`): when UVA is unavailable or CPU offload is on, it allocates pinned host buffers (`_host_ids`, per-plane host tables), gathers host rows (`stage_rows`), and issues per-plane non-blocking H2D copies (`dst.copy_(src, non_blocking=True)`) into fixed GPU staging buffers before each forward; `start_prefetch` is a no-op. Those host-gather and H2D copies sit outside the GPU kernel scope and do not appear as distinct `memcpy` events attributed to Engram in the traces, so both GPU kernel time and ENGRAM scope wall/CPU time are reported below.

| Metric | Single request | C16 profile |
|---|---:|---:|
| Engram GPU kernel time | **17.953 ms** (168 kernels) | **268.496 ms** (485 kernels) |
| — `ENGRAM_LOOKUP` | 6.997 ms | 103.959 ms |
| — `ENGRAM` | 10.857 ms | 164.076 ms |
| — `ENGRAM_IDS` | 0.099 ms | 0.462 ms |
| Share of GPU kernel time | **0.69%** | **0.73%** |
| Share of GPU kernel + memcpy time | 0.69% | 0.73% |
| ENGRAM scope wall time | 19.521 ms | **976.676 ms** (prefill) |
| PREFETCH_SCOPE wall time | 4.789 ms | 50.949 ms |
| Explicit H2D / D2H bytes & time attributed to Engram | **0 bytes / 0.000 ms** (5 memcpy events) | **0 bytes / 0.000 ms** (883 memcpy events) |
| CPU runtime in Engram scope | 5.904 ms | 132.071 ms |
| CPU sync wait | 0.019 ms | 0.198 ms |
| CPU memcpy API time | 0.647 ms | 12.256 ms |
| Total CUDA memcpy in whole trace | 3.770 ms | 40.194 ms (0.10% of wall) |

Platform monitor over the job window: PCIe RX mean 2.23 MiB/s (max 36.5), TX mean 1.54 MiB/s (max 12.07), NVLink 0 (single GPU) — no PCIe saturation signal; VRAM reached 79,740 / 81,559 MiB (97.77%) at the last bucket.

**Conclusion:** Engram CPU offload is **not the primary bottleneck** for this 128K cold-prefix workload. Its GPU kernels are <1% of kernel time and its scope wall (0.98 s C16) is 1.4% of the 70.1 s profiled forward wall; sync wait is 0.2 ms. Disabling `cpu_offload` would move the ~20.5 GB FP8 Engram table into GPU memory while the 1×H100 service already peaks at 97.8% VRAM, so `cpu_offload=false` is not feasible on 1×H100 and could only be tested with 2×H100 headroom (not available in this iteration).

### 2.4 Python scheduling / queueing (queue wait vs prefill vs decode)

Server-side request timing from the recipe `/metrics` windows (vLLM request metric histograms):

| Phase | Single request | C16 (16 requests, max_tokens=32) |
|---|---:|---:|
| Queue wait (`request_queue_time_seconds`) | **0.08 ms** mean | **14,576.81 ms** (14.58 s) mean |
| Prefill (`request_prefill_time_seconds`) | **2,436.81 ms** (2.44 s) mean | **3,797.05 ms** (3.80 s) mean |
| Decode (`request_decode_time_seconds`) | **233.17 ms** mean | **8,795.15 ms** mean (profiled 32-token requests, inflated) |
| Inference (`request_inference_time_seconds`) | **2,669.99 ms** mean | **12,592.20 ms** mean (= prefill + decode) |
| TTFT (`time_to_first_token_seconds`) | **2,477.13 ms** mean | **18,824.57 ms** (18.82 s) mean |
| Inter-token latency | 8.64 ms (n=27) | 648.49 ms (n=217; profiler-contended) |
| Request time per output token | 3.70 ms | 283.71 ms |
| Counters | prompt 99,793, gen 64, requests 1, preemptions 0, prefix queries/hits 0 | prompt 1,522,381, gen 512, requests 16, preemptions 0, prefix queries/hits 0 |
| Client view | elapsed 3.799 s, TTFT 3.567 s | wall **38.7221 s**, TTFT min 4.858 / mean **20.3595** / p50 18.907 / p95 **37.3589** / max 37.3589 s, elapsed mean 29.161 s |

Derived breakdown:
- **Single request**: queue 0.0% (0.08 ms), prefill **91.3%** of inference time (2.44 s of 2.67 s), decode 8.7% (0.23 s); TTFT 2.48 s ≈ prefill 2.44 s + queue.
- **C16**: mean queue wait **14.58 s = 77.4% of mean TTFT 18.82 s** and **50.0% of mean client elapsed 29.16 s**; mean prefill 3.80 s = 20.2% of TTFT / 13.0% of client elapsed; mean decode 8.80 s = 30.2% of client elapsed (profiled 32-token decode; real decode tail in fast_probe is ~10 s of 48.70 s wall).
- Queue wait arises because one 128K request chunk (`max_num_batched_tokens=32768`) occupies prefill GPU compute for seconds while the other 15 requests wait (FCFS); with B=16 all prefill work serialized on one GPU, mean queue ≈ 14.6 s.

**Python / CPU launch overhead (profiler runtime events):**

| Metric | Single prefill | C16 prefill | C16 unknown phase |
|---|---:|---:|---:|
| GPU kernel time | 2,326.822 ms | 36,510.008 ms | 0 ms |
| CPU runtime total | 1,436.369 ms | **26,100.158 ms** | 2,363.309 ms |
| — launch | 1,423.615 ms | **25,981.297 ms** | 1,373.840 ms |
| — sync | 0.019 ms | 0.198 ms | 151.589 ms |
| — memcpy API | 5.991 ms | 29.388 ms | 825.215 ms |
| Runtime events | 15,573 | **208,964** | 17,934 |
| torch CPU op time | 4,191.41 ms | **47,595.92 ms** | 4,373.82 ms |
| Forward wall | 4,730.83 ms (16 forwards) | 70,127.45 ms (188 forwards) | 1,509.20 ms (47 forwards) |
| CUDA graph replays | 283 graphs, 665.28 ms wall, 36.60 ms launch CPU | 269 graphs, 485.82 ms wall, 94.58 ms launch CPU | 0 |

Decode already runs through CUDA graphs (`cudagraph_mode=FULL_DECODE_ONLY`); prefill is fully eager (`compilation_config.mode=0`) with **110,287 GPU kernel events** and **208,964 runtime events** for 188 prefill forwards, and CPU op time (47.6 s) exceeds GPU prefill kernel time (36.5 s). This is the **secondary hotspot**: Python/CPU launch and eager elementwise/dispatch work. `torch.compile` plus piecewise/full CUDA graphs and launch-reducing/fusing compilation is the direct candidate lever; it should also fuse some of the eager MoE/aux kernels (`_hc_up_gate_mix_triton_kernel` 2.04 s, `_hc_combine_norm_kernel` 2.30 s, expand/finalize 2.45 s, `scale_1x128` dispatch).

### 2.5 Platform monitor metrics (job window)

`probe-v` platform monitor payload (43 compute buckets ×30 s, 6 app-metric points; `request_metrics_available=false` but app series present; sanitized summary saved in this run's `monitor-summary.json`):

| Metric | min | mean | max | last |
|---|---:|---:|---:|---:|
| GPU utilization % (nonzero buckets: 2, mean 100.0) | 0 | 4.65 | 100.0 | 0 |
| SM utilization % | 0 | 1.46 | 25.14 | 0 |
| Tensor core utilization % | 0 | 0.30 | 5.20 | 0 |
| Memory activity % | 0 | 2.56 | 55.0 | 0 |
| DRAM bandwidth utilization % | 0.0005 | 0.64 | 10.83 | 0.0006 |
| VRAM used (MiB) / total 81,559 | 480 | 19,218 | **79,740 (97.77%)** | 79,740 |
| GPU power (W) | 70.9 | 91.0 | 259.0 | 119.4 |
| GPU temperature (°C) | 26 | 27.4 | 39 | 29 |
| SM clock (MHz) | 345 | 801 | 1,980 | 1,980 |
| CPU utilization % | 2.33 | 5.48 | 22.64 | 8.62 |
| Host memory % | 2.64 | 9.35 | 27.63 | 27.63 |
| PCIe RX (MiB/s) | 0.41 | 2.23 | 36.50 | 0.41 |
| PCIe TX (MiB/s) | 0.56 | 1.54 | 12.07 | 0.56 |
| App: prompt tok/s (6 scrapes) | 0 | 5,689.5 | 10,436.3 | 0 |
| App: generation tok/s | 0 | 4.12 | 7.04 | 0 |
| App: request success total (last) | — | — | 19 | 19 |
| App: preemptions / prefix hits / prefix queries | 0 | 0 | 0 | 0 |

The bucket sampler is coarse and covers the whole 21-min job including long prefetch/load windows; it confirms sparse SM occupancy, high VRAM utilization (97.8% of 80GB at peak under `gpu_memory_utilization=0.94` + near-limit KV pool), and no PCIe saturation. Component timing conclusions rely on the torch-profiler traces, not SM% alone.

## 3. First hotspot and iteration-2 targets

**First real hotspot (by GPU kernel time, both single and C16): prefill compute, dominated by MoE.**
- C16 prefill GPU kernel = 36,510.008 ms = 99.51% of all GPU kernel time = **94.3% of the 38.722 s profiled wall** (prefill isolates via max_tokens=32).
- MoE = **46.72% of prefill** (~17.06 s): experts grouped GEMMs (`scale_1x128` 6.40 s + deep_gemm 4.26 s) + expand/finalize 2.45 s + router `_hc_up_gate_mix_triton` 2.04 s (+ shared experts/other).
- Full Attention/QSA = **25.77%** (~9.41 s; sparse split-k 6.57 s + indexer 1.63 s).
- GDN = **17.61%** (~6.43 s; cutlass_3x_gemm 2.72 s).
- Single request prefill ranking is identical: MoE 48.47%, Full Attention 26.45%, GDN 14.93%, Other 9.40%, Engram 0.75%.

**Secondary hotspot: eager prefill Python/CPU launch + auxiliary kernels** (C16: 25.98 s CPU launch, 47.60 s CPU op, 208,964 runtime events; `_hc_up_gate_mix_triton` 2.04 s, `_hc_combine_norm` 2.30 s, expand/finalize 2.45 s; prefill is not CUDA-graphed, while decode already is).

**Latency/scheduling hotspot: queue wait** (C16 mean 14.58 s = 77.4% of mean TTFT; prefill mean 3.80 s = 20%; decode tail beyond prefill ~10 s of 48.70 s fast_probe wall). Large `max_num_batched_tokens=32768` chunks cause head-of-line waiting among the 16 long requests; r12 showed raising to 131072 severely regressed C16 (342.37 tok/s, 21.97 TPS/$ vs 614.29 tok/s, 39.43 TPS/$), so probing downward (16,384 / 8,192) is a justified scheduling/TTFT experiment, though it may add launch/chunk overhead.

**Engram CPU offload is not the bottleneck** (0.73% GPU kernel time; 0.98 s scope wall C16; 0.2 ms sync wait; no explicit Engram H2D/D2H memcpy events; PCIe unsaturated; 97.8% VRAM makes `cpu_offload=false` infeasible on 1×H100).

**Planned next iterations (each targets a profiled segment):**
1. **MoE/prefill compute & eager launch**: enable `torch.compile` (`compilation_config.mode` > 0) with piecewise/appropriate CUDA graphs to fuse/reduce the router/combine/expand/finalize and auxiliary kernels and eliminate eager prefill launch overhead; expected to shorten C16 prefill CPU launch (25.98 s) and auxiliary prefill kernel segments (MoE router/combine/expand/finalize, other 9.33%).
2. **`max_num_batched_tokens` downward probe** (32768 → 16384 or 8192, top-level override without recipe republish) targeting C16 queue wait/TTFT and VRAM headroom; measure whether lower chunking helps or hurts throughput.
3. If budget/2× placement allows: 2×H100 baseline/candidate comparison (TP1×DP2 / TP2) and `engram_config.cpu_offload` feasibility check with memory accounting; otherwise document 1×H100 contingency clearly.
4. Scheduling/decoding knobs (`max_num_seqs`, MTP `num_speculative_tokens`, `long_prefill_token_threshold` / `scheduling_policy` if recipe CLI updated) as budget permits.

## 4. Frozen fast_probe result on the profiled service (1×H100 contingency)

From bench job `job_01MAYAJ8ZXK3NQFX6CMFWTKJXG` (`work/bench-i1-artifacts/evaluation/summary.json`):

| Metric | Value |
|---|---:|
| `aggregate_output_tps_c16_min` | **476.1000735188524 tok/s** |
| `c16_rep1` / `c16_mean` / `c16_stability_ratio` | 476.1000735 / 476.1000735 / 1.0 |
| `c16_wall_sec` | 48.704046 s |
| `tps_per_gpu` | 476.1000735 tok/s/GPU |
| `throughput_per_gpu_dollar` (476.1000735 / 1 / 7.79) | **61.116826 TPS/($/hr)** |
| `ttft_p95_sec` | 38.651038 s |
| `quality_dev` | 5/5 passed, pass_rate 1.0, failed_families [] |
| `long_context` | 16/16 answer_ok, finish_stop, reasoning_observed, nonempty_final; prompts 65,769–123,233; mean completion 1,449.25 tokens; errors [] |
| cold-prefix integrity | `cached_tokens_total=0`, unreported 21, unique nonces true, unique prompt sha256 true, total_requests 23 |
| `c1_output_tps` / `c4_output_tps` | null (not in fast_probe) |
| `cold_start_ready_sec` (job created → READY) | **2,080.160 s** (12:00:09.099 → 12:34:49.259) — **>1200 s gate**; breakdown: scheduling queue wait 936.304 s (15.6 min), scheduled → READY 1,143.857 s (19.1 min, ≤1200), REPLICA_REQUESTED → READY 2,066.871 s |
| Inference job cost / cleanup | **$5.4989**; cancelled, `service_status=DELETED`, `cleanup_confirmed=true`, replicas active 0 / ready 0, billable_seconds 2541 (billed from creation including queue wait) |

**Honest gate status:** quality_dev 5/5 (pass), long_context 16/16 (pass), cached_tokens 0 (pass), c16 stability 1.0 (pass); throughput_per_gpu_dollar 61.1168 < 178.3858 (fail to target), aggregate_output_tps_c16_min 476.1001 < 2779.2501 (fail to target), ttft_p95 38.6510 > 4.2017 (fail), c1_output_tps not measured in fast_probe, cold_start_ready_sec 2080.16 > 1200 (fail on created→READY, though scheduled→READY 1143.86 ≤1200; excess from scheduler queue wait), hardware is 1×H100 contingency rather than the frozen 2×H100 target (2× placements failed/were unavailable).

## 5. Artifacts

- `work/probe-v/profile_report_single.json`, `profile_report_c16.json` — raw `/profile/report` payloads (torch profiler traces with CPU/CUDA events)
- `work/probe-v/profile_analysis.json`, `profile_analysis_stdout.txt` — component/phase/kernel/engram/phase-metrics analysis
- `work/probe-v/single_request.json`, `c16_requests.json`, `c16_client_summary` (inside analysis), `metrics_before_single.txt`, `metrics_after_single.txt`, `metrics_before_c16.txt`, `metrics_after_c16.txt`, `metrics_final.txt`
- `work/probe-v/platform_monitor_metrics.json`, `monitor_summary.json` — platform `/monitor/metrics` raw + summary
- `work/probe-v/profile_inspect_before.json`, `profile_inspect_after.json`, `warmup0_calibration.json`, `warmup1_long.json`
- `work/bench-i1-artifacts/evaluation/summary.json`, `requests.jsonl`, `reward.txt` — frozen fast_probe outputs (bench Job `job_01MAYAJ8ZXK3NQFX6CMFWTKJXG`)
- `work/inference-i1-profile-1x-v.job.json`, `bench-i1-fast.job.json` — job specs
- Captured `el job get job_01MAY8BDCG4DZGRQ1T9A9NT3FY --json` at cleanup (DELETED, cleanup_confirmed=true, cost $5.4989)
