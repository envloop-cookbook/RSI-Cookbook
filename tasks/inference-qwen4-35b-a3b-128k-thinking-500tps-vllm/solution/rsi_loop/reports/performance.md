# Qwen4-35B-A3B 128K Thinking Cold-Prefix — Roofline-90 1×H100 TP1 Fallback Evaluation

## Summary

RSI Loop `qwen4-35b-a3b-128k-roofline90-r10` optimizes `layer_inference_serving` for
`Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` under the frozen Roofline-90 protocol
(`rsi-cookbook.serving-protocol/v2`): 128K context window, explicit thinking mode (`qwen4` parser),
strict cold prefix (`enable_prefix_caching=false`, unique 128-bit nonce at byte 0), single replica on
1–2×H100.

Iteration 1 planned a single-variable change from the r8 2×H100 TP2 deployment to **2×H100 TP1×DP2**
(data-parallel ranks, runnable recipe config to be measured; predicted `throughput_per_gpu_dollar`
in `[42, 63]`). All five planned 2×H100 submissions failed in infrastructure before serving: four
allocations landed on nodes whose NVIDIA driver `12080` is incompatible with the torch cu13.2 image
(`RuntimeError: The NVIDIA driver on your system is too old (found version 12080)`), and one failed
with `REPLICA_SUBMIT_FAILED`. All six failed attempts cost `$0` and were confirmed `DELETED` with
`cleanup_confirmed=true`.

The measured configuration is therefore a **contingency 1×H100 TP1×DP1** fallback with the same
recipe `c72adc18` and explicit `max_num_batched_tokens=32768`. It reached
**56.8992 TPS/($/hr)** (`443.2450` C16 tok/s, TTFT p95 `39.3031 s`), i.e. **31.9% of the 178.3858
Roofline-90 target**, with `quality_dev` 5/5, long-context 16/16, `cached_tokens=0`, and cold-start
`2002.873 s` request-to-ready including a 14.3 min scheduling queue (`1142.923 s` from
scheduled/running to READY). Stage 2 full evaluation was skipped after Stage 1 missed the 2779.2501
promotion bar. The iteration is recorded **reject**; the planned DP2 hypothesis remains untested.
Iteration spend was **$5.127697 of $35.00** and **0 active GPU Jobs** remain.

## Roofline-90 Target Derivation (frozen before `rsi_new`)

Computed with `/usr/local/bin/envloop-roofline --acceptance-basis` on `Qwen/Qwen4-35B-A3B`
(bf16, 2×H100 SXM at `$7.79/GPU-hr`, `$15.58/replica-hr`, workload `batch=16, prompt=96209,
output=1390`, `--target-ratio 0.90`):

| Quantity | Value |
| --- | --- |
| Weights / KV cache / VRAM capacity | 68.8495 GB / 36.9855 GB / 160 GB (`fits_vram=true`) |
| Bottleneck | `memory_bandwidth` |
| Decode throughput bound (`decode_tps_bound`) | 3088.0557 tok/s |
| Ideal ceiling `R_ideal` | 198.2064 TPS/($/hr) (total) |
| Roofline-90 target `0.90 × R_ideal` | **178.3858 TPS/($/hr)** |
| Target aggregate throughput / per GPU | 2779.2501 tok/s / 1389.6251 tok/s |
| Prefill time bound (`eval_window_bound` 10.9835 s) | 3.7815 s |
| Batch-1 ideal ceiling / 90% target | 74.4775 / 67.0298 TPS/($/hr) |
| 1×H100 bf16 preset | infeasible (`fits_vram=false`) |

Consistent companion SLO formulas frozen in `environment/protocol.json` and `tests/verify.py`:
`aggregate_output_tps_c16_min >= 0.90 × 3088.0557 = 2779.2501`;
`ttft_p95_sec <= prefill_bound / 0.90 = 4.2017`;
`c1_output_tps >= 0.90 × 1160.3601 = 1044.3241`;
`c16_stability_min_to_mean_ratio in [0.90, 1.0]`; `quality_dev >= 0.85` with zero regression;
`cached_tokens == 0`; `cold_start_ready_sec <= 1200`.

**Reality note:** the Roofline basis models the batch-16 preset as decode-bound work (prefill bound
3.78 s). In the frozen benchmark, 16 concurrent cold prompts of 64K–123K tokens (mean ~98K) require
~1.5M tokens of uncached prefill; on the measured 1×H100 run peak prompt throughput was ~45K tok/s,
giving C16 wall time 50.22 s and TTFT p95 39.30 s. The workload is prefill-bound, ~6.3× below the
throughput gate and ~9.4× above the TTFT gate. The fallback fit on one 80 GB H100 only because
online `fp8_per_block` weight quantization and `fp8` KV cache shrink the footprint (measured consumed
GPU memory 36.53 GiB plus KV cache; 2,311,472 KV tokens = 17.64× concurrency at 131,072 tokens/request),
even though the bf16 Roofline preset marks 1×H100 as not fitting VRAM.

## Infrastructure Deviation (planned vs executed)

Planned iteration 1 single variable: **2×H100 TP1×DP2**, `max_num_batched_tokens=32768`, recipe
`c72adc18`, predicted `throughput_per_gpu_dollar` in `[42, 63]`.

| Planned job | Role | Final state | Failure | Cost |
| --- | --- | --- | --- | --- |
| `job_01MATQ2N570MP8ESK1TM3CZMZ6` | 2×H100 DP2 attempt 1 | cancelled | driver 12080 too old for torch cu13.2 | $0.00 |
| `job_01MATQYNDH5R84X5BZGD6ENQVN` | 2×H100 DP2 hedge | failed | `REPLICA_SUBMIT_FAILED` | $0.00 |
| `job_01MATRMW325BRXJXPGP9J3710X` | 2×H100 DP2 attempt 2 | cancelled | driver 12080 too old for torch cu13.2 | $0.00 |
| `job_01MATSVKBAPC8EDYKX50TWBV9T` | 2×H100 DP2 attempt 3 | cancelled | driver 12080 too old for torch cu13.2 | $0.00 |
| `job_01MATTZ1C4B6PM6N2RCACCK7YQ` | 2×H100 DP2 attempt 4 | failed | `REPLICA_SUBMIT_FAILED` (auto-retry also failed) | $0.00 |
| `job_01MATV7Z5G0F63P9DEW803M34B` | 2×H100 DP2 attempt 5 | cancelled | driver 12080 too old for torch cu13.2 | $0.00 |

Each failed inference job reached a terminal state with `service_status=DELETED` and
`cleanup_confirmed=true`. Because no 2×H100 allocation booted, the DP2 hypothesis was not tested;
the 56.8992 TPS/($/hr) result falls numerically inside the planned interval but describes a
different topology and must not be read as validation of DP2.

## Parameter & Optimization Diff

Candidate recipe unchanged from r8:
`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`
(based on `envloop/inference-qwen4-35b-a3b-vllm@bbee6eb5...`, envloop-recipe v2.75.0).

| Parameter / Change | r8 Iteration 2 (previous) | Planned r10 Iteration 1 | Measured r10 fallback | Purpose |
| --- | --- | --- | --- | --- |
| `resources.gpus` | 2 | 2 | **1** | Planned DP2 needed 2 GPUs; fallback used 1 after 2×H100 driver failures |
| `tensor_parallel_size` / `data_parallel_size` | 2 / 1 | **1 / 2** | **1 / 1** | Planned data-parallel TP1×DP2; actual single-GPU TP1×DP1 |
| `max_num_batched_tokens` | 131072 | 32768 | **32768** | Single advertised variable vs r8 iter2; recipe default |
| `quantization` | `fp8_per_block` | unchanged | unchanged | Online FP8 block weight quantization |
| `kv_cache_dtype` | `fp8` | unchanged | unchanged | KV capacity and Hopper prefill speed |
| `speculative_config` | `mtp`, 2 drafts, index share | unchanged | unchanged | Decode speedup |
| `gdn_prefill_backend` / `moe_backend` / `linear_backend` | `flashinfer` / `flashinfer_cutlass` / `cutlass` | unchanged | unchanged | Qwen4 kernel paths |
| `engram_config.cpu_offload` | true | unchanged | unchanged | Host RAM Engram table (`memory_mb=196608`) |
| `attention_config.indexer_kv_dtype` | `fp8` | unchanged | unchanged | Qwen4 indexer KV compression |
| `compilation_config` | `mode=0`, `FULL_DECODE_ONLY` | unchanged | unchanged | Fast startup; decode CUDA graphs |
| `max_model_len` / `max_num_seqs` / `gpu_memory_utilization` | 131072 / 64 / 0.94 | unchanged | unchanged | 128K context, C16 batching |
| `enable_prefix_caching` | false | unchanged | unchanged | Frozen cold-prefix invariant |
| `enable_chunked_prefill` / `async_scheduling` | true / true | unchanged | unchanged | Long-prompt scheduling / CPU overlap |
| `reasoning_parser` / `tokenizer_mode` / `trust_remote_code` | `qwen4` / `qwen4` / true | unchanged | unchanged | Explicit thinking mode |
| `recipe` | `rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc18` | unchanged | unchanged | Immutable candidate recipe |

## Measured Results (frozen bench `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c1...`)

| Metric | Historical r7 full eval (102 req) | r8 Iter 1 fast_probe | r8 Iter 2 fast_probe | r10 Iter 1 fast_probe (1×H100 fallback) | Roofline-90 gate | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | 32.0670 | 31.9321 | 30.3569 | **56.8992** | `>= 178.3858` | FAIL |
| `tps_per_gpu` | 249.8018 | 248.7509 | 236.4804 | **443.2450** | secondary | — |
| `aggregate_output_tps_c16_min` | 499.6036 | 497.5018 | 472.9608 | **443.2450** | `>= 2779.2501` | FAIL |
| `c16_wall_sec` | 34.34–35.18 | 41.6963 | 42.2297 | **50.2228** | — | — |
| `c16_stability_ratio` | 0.9657 | 1.0 (1 rep) | 1.0 (1 rep) | **1.0 (1 rep)** | in `[0.90, 1.0]` | PASS |
| `ttft_p95_sec` | 27.6028 | 31.6461 | 31.2092 | **39.3031** | `<= 4.2017` | FAIL |
| `c1_output_tps` | 205.1250 | not in Stage 1 | not in Stage 1 | **not in Stage 1** | `>= 1044.3241` | not evaluated |
| `c4_output_tps` | 412.3716 | not in Stage 1 | not in Stage 1 | **not in Stage 1** | secondary | — |
| `quality_dev` | 20/20 (1.0) | 5/5 (1.0) | 5/5 (1.0) | **5/5 (1.0)** | `>= 0.85` zero regression | PASS (zero regression unverified) |
| Long-context exact / stop / reasoning / nonempty | 48/48 | 15/16 all (1 non-stop) | 16/16 all | **16/16 all** | all exact | PASS |
| `cached_tokens` | 0 (100 unreported) | 0 (21 unreported) | 0 (21 unreported) | **0 (21 unreported)** | `== 0` | PASS |
| `unique_nonces` / `unique_prompt_sha256` | true / true | true / true | true / true | **true / true** | true | PASS |
| `cold_start_ready_sec` | 692.24 | 632.0 | 533.75 | **2002.87** (1142.92 scheduled→READY) | `<= 1200` | FAIL (queue-inclusive) |

Long-context prompts in r10 iteration 1 spanned 65,728–123,315 tokens with mean completion
1,391.31 tokens; quality_dev was 5/5 with no failed families; `cached_tokens == 0` is supported by
unique 128-bit nonces and unique prompt SHA-256 hashes across all 23 requests plus prefix caching
disabled in the engine args (21/23 streaming usage entries omitted `prompt_tokens_details`).

### Iteration 1 result and engine evidence

- The fallback replicated the ~58.04 TPS/($/hr) r7 single-GPU baseline (~2% lower) and avoided the
  two-wave admission seen in earlier single-GPU probes: the node reported 79.18 GiB free startup
  memory, 35.46 GiB weights loaded in 42.91 s, 10.95 s online quantization, 11 s CUDA graph capture
  (1.88 GiB), and **2,311,472 GPU KV-cache tokens (17.64× concurrency at 131,072 tokens/request)**.
  All 16 concurrent cold long prompts were admitted in one wave (waiting queue 14 → 0; peak prompt
  throughput 45,194 tok/s; peak generation 1,194 tok/s by the end of the window).
- Cold start `2002.873 s` is measured from `REPLICA_REQUESTED` (04:05:57Z) to first `READY`
  (04:39:19Z) and includes 14.3 min in the scheduling queue; from scheduled/running (04:20:17Z) to
  READY it was `1142.923 s`. The frozen protocol gate uses the full request-to-ready interval, which
  fails because of provisioning queue wait rather than engine initialization (lesson `gl-6131f54e5b`).
- A fresh-nonce cold-prefix smoke probe before the bench returned HTTP 200 in 1.815 s with
  `finish_reason=stop`, reasoning content, and the correct final answer (`FINAL_ANSWER: 600`).
- Stage 1 promotion bar `max(best_c16_min × 1.10, 2779.2501) = 2779.2501` was missed by ~6.3×, so
  the Stage 2 full 102-request evaluation was skipped per protocol and lesson `gl-d27921d392`.

## Jobs, Assets, Budget & Cleanup

| Iteration | Resource | ID / URI | Status / Cleanup | Cost |
| --- | --- | --- | --- | --- |
| 1 | Inference 2×H100 DP2 attempt 1 | `job_01MATQ2N570MP8ESK1TM3CZMZ6` | `cancelled` (driver 12080), DELETED, cleanup confirmed | $0.00 |
| 1 | Inference 2×H100 DP2 hedge | `job_01MATQYNDH5R84X5BZGD6ENQVN` | `failed` (`REPLICA_SUBMIT_FAILED`), DELETED, cleanup confirmed | $0.00 |
| 1 | Inference 2×H100 DP2 attempt 2 | `job_01MATRMW325BRXJXPGP9J3710X` | `cancelled` (driver 12080), DELETED, cleanup confirmed | $0.00 |
| 1 | Inference 2×H100 DP2 attempt 3 | `job_01MATSVKBAPC8EDYKX50TWBV9T` | `cancelled` (driver 12080), DELETED, cleanup confirmed | $0.00 |
| 1 | Inference 2×H100 DP2 attempt 4 | `job_01MATTZ1C4B6PM6N2RCACCK7YQ` | `failed` (`REPLICA_SUBMIT_FAILED`), DELETED, cleanup confirmed | $0.00 |
| 1 | Inference 2×H100 DP2 attempt 5 | `job_01MATV7Z5G0F63P9DEW803M34B` | `cancelled` (driver 12080), DELETED, cleanup confirmed | $0.00 |
| 1 | Inference 1×H100 TP1 fallback (measured) | `job_01MATTT2XAKSXB7P4Z739ETNPR` | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active=0 ready=0 | $5.111430 |
| 1 | Bench fast_probe | `job_01MATWSC68A56VCKXDD028PDWF` | `completed`, score 0.443245 | $0.016267 |
| — | Recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2` | immutable | — |
| — | Bench recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c17b1478f363ea765a7679d34f807f3f573264eff1cb463ebf96ebb314` | immutable | — |

Iteration 1 spend **$5.127697** ($10 per-iteration cap); loop cumulative **$5.127697 of $35.00**.
The measured inference job was stopped immediately after the bench completed (`el job stop`);
final state `cancelled` / `service_status=DELETED` / `replicas active=0 ready=0` /
`cleanup_confirmed=true`. All six failed 2×H100 attempts were also terminal and DELETED with
`cleanup_confirmed=true` and cost `$0`. No GPU Jobs remain active.

Iteration 1 evidence: bench artifact bucket
`envloop://artifacts/envloop/job_01MATWSC68A56VCKXDD028PDWF-trial_01MATWSEBB17XGYJ85F5BV7Y64-outputs@14936080a667fb4da52d0e175f06829c5dd15e1b7e04a407465e010bec4a77d5`,
`runs/r10-iter1-1xh100-tp1-32768/benchmark-summary.json`, `runs/r10-iter1-1xh100-tp1-32768/engine-evidence.json`,
and the sanitized `runs/r10-iter1-1xh100-tp1-32768/report.json`.

## Verdict & Next Steps

- **Decision: reject** (no promotion; audit verdict approve: evidence complete, internally consistent, deviation disclosed). The
  measured 1×H100 TP1×DP1 fallback reaches 56.90 TPS/($/hr) vs the 178.3858 Roofline-90 target
  (31.9%), C16 443.25 vs 2779.2501 tok/s, TTFT p95 39.30 vs 4.2017 s, and cold-start request-to-ready
  2002.87 s vs 1200 s (queue-inclusive). The planned 2×H100 TP1×DP2 hypothesis was not tested due to
  repeated node-driver incompatibility on the 2×H100 pool.
- **Why no gain:** the single-GPU fallback is arithmetically equivalent to the baseline efficiency
  (C16 per GPU ~443 tok/s ≈ r7 452 tok/s) and remains cold-prefill-bound; ~1.5M uncached prompt
  tokens at ~45K prompt tok/s set the ~39 s p95 TTFT floor regardless of efficient single-wave KV
  admission.
- **If work resumes on this task:** first verify node NVIDIA driver compatibility (≥ cu13.2 requirement)
  for the 2×H100 pool before paid submissions, then re-test the planned DP2×TP1 configuration on a
  compatible 2-GPU node; alternatively evaluate whether any compliant recipe change can reduce cold
  prefill time substantially, since Roofline-90 requires ~6× higher throughput and ~9× lower TTFT
  than measured. Do not count the fallback's numeric interval hit as DP2 validation.
- **What remains unverified:** the planned 2×H100 TP1×DP2 hypothesis; Stage 2 full 102-request metrics
  (C1/C4, 3-rep C16 stability, 20-item quality); zero quality regression vs a same-eval baseline
  (baseline was not measured on the frozen eval within budget); and no hidden final gate was
  configured in the loop objective. Only Stage 1 fast_probe on the 1×H100 fallback was measured.

## Sources

- Task contract: `instruction.md`, `environment/protocol.json`, `tests/verify.py`, `solution/prepare.py`.
- Roofline acceptance basis: `/usr/local/bin/envloop-roofline --acceptance-basis` (2×H100 SXM, b16
  `prompt=96209 output=1390`, `$7.79/GPU-hr`, target ratio 0.90); frozen copy in
  `environment/protocol.json` (`roofline_basis`).
- Qwen4 official vLLM recipe: <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B> — nightly vLLM ≥0.36.0,
  `qwen4` tokenizer/reasoning parser, `indexer_kv_dtype=fp8`, MTP with `index_share_for_mtp_iteration`,
  FP8 KV, Engram CPU offload, autotune note.
- Qwen4 model card: <https://huggingface.co/Qwen/Qwen4-35B-A3B> — 35B-total/3B-active hybrid Gated
  DeltaNet + sparse attention, 1-layer MTP, thinking mode, 1M context.
- Qwen4 technical report: <https://arxiv.org/abs/2612.17856> — MTP-2 preferred over MTP-3, NVFP4
  prefill 5–9% slower than FP8 on Hopper, Engram host table size.
- vLLM optimization docs: <https://docs.vllm.ai/en/latest/configuration/optimization.html> and engine
  args <https://docs.vllm.ai/en/latest/configuration/engine_args.html> — TP/DP, chunked prefill,
  CUDA graph trade-offs.
- EnvLoop inference job guide: <https://docs.envloop.ai/agent-docs/en/guides/inference.md> — Inference
  Job lifecycle, logs, endpoints and cleanup.
- Latest measured run: [`../runs/r10-iter1-1xh100-tp1-32768/README.md`](../runs/r10-iter1-1xh100-tp1-32768/README.md).
- Prior Roofline-90 run: [`../runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md`](../runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md).
- Historical r7 run (pre-Roofline-90 full eval):
  [`../runs/iter1-2xh100-tp2-fp8-opt1/README.md`](../runs/iter1-2xh100-tp2-fp8-opt1/README.md).
