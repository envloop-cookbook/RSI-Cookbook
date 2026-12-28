# Qwen4-35B-A3B 128K Thinking Cold-Prefix — Roofline-90 2×H100 Evaluation (r12)

## Summary

RSI Loop `qwen4-35b-a3b-128k-roofline90-r12` optimizes `layer_inference_serving` for
`Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920` under the frozen Roofline-90 protocol
(`rsi-cookbook.serving-protocol/v2`): 128K context window, explicit thinking mode (`qwen4` parser),
strict cold prefix (`enable_prefix_caching=false`, unique 128-bit nonce at byte 0), single replica on
1–2×H100.

The Roofline target `throughput_per_gpu_dollar >= 178.3858 TPS/($/hr)` is 90% of the offline
`envloop-roofline` ideal ceiling `198.2064` for the 2×H100 SXM bf16 batch-16 preset, which implies
`aggregate_output_tps_c16_min >= 2779.2501`, `ttft_p95_sec <= 4.2017`, and `c1_output_tps >= 1044.3241`.
Three measured iterations on 2×H100 deployments reached:

| Iteration | Single variable | C16 min (tok/s) | TPS/($/hr) | TTFT p95 (s) | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | `tensor_parallel_size 2 -> 1`, `data_parallel_size 1 -> 2` (TP1×DP2) | **614.29** | **39.4283** | **27.41** | reject (best honest result, 22.1% of target) |
| 2 | `moe_backend: flashinfer_cutlass -> deep_gemm` | 560.34 | 35.9651 | 32.25 | reject (-8.8% vs iter 1) |
| 3 | `max_num_batched_tokens: 32768 -> 131072` | 342.37 | 21.9748 | 56.96 | reject (-44.3% vs iter 1) |

Iteration 1 is the best honest result at **39.4283 TPS/($/hr)** (22.1% of the Roofline-90 target),
with C16 614.29 tok/s and TTFT p95 27.41 s. Stability, quality (5/5), long-context exact answers
(16/16 in iterations 1 and 2; 15/16 in iteration 3 with one `max_tokens=2048` length cap), cold-prefix
and cold-start gates passed in iteration 1; the throughput, TTFT and C16 gates failed decisively.
Stage 2 full evaluation was skipped per the frozen funnel in every iteration, and all three iterations
are recorded **reject**. Both single-variable follow-ups regressed, confirming a plateau far below the
target. Total loop spend was **$14.201194 of $35.00**, with **0 active GPU Jobs remaining**.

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

**Reality note:** the Roofline basis models the batch-16 preset as if the window covered decode-bound
work (prefill bound 3.78 s). In the frozen benchmark, 16 concurrent cold prompts of 64K–123K tokens
(mean ~98K) require ~1.5M tokens of uncached prefill; measured aggregate prompt throughput is
~34K–41K tok/s, giving a wall time of ~37–64 s and TTFT p95 of ~27–57 s. The measured serving state is
therefore prefill/queue-bound, 4.5× below the throughput gate and 6.5× above the TTFT gate even in the
best iteration. The protocol deliverable is internally consistent and honest about gate failures; the
Roofline-90 gates remain stretch targets that are not reachable on 2×H100 under cold full-prompt prefill.

## Parameter & Optimization Diff

Candidate recipe published from `envloop/inference-qwen4-35b-a3b-vllm@bbee6eb5...`
(envloop-recipe v2.75.0, including the `CUDA_HOME`/nvcc toolchain environment):

`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2`

Iteration 2 published a single-variable recipe version:
`envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@ef4b0c11d349bc779ae83c2e165ccec08a1743e43150b0e2bcf1908673d8cfa2`
(DeepGEMM MoE), which was rejected; iteration 3 reverted to `c72adc18` and changed only a Job param.

| Parameter / Change | Base / historical r7 | r12 best (iteration 1) | r12 iterations 2–3 | Purpose |
| --- | --- | --- | --- | --- |
| `tensor_parallel_size` / `data_parallel_size` | 1 / 1 or DP2 | **1 / 2 (TP1×DP2, 2×H100)** | unchanged (TP1×DP2) | Iter 1 single variable vs r8 TP2 parent: remove TP collectives; each GPU serves 8 of 16 cold prompts independently |
| `max_num_batched_tokens` | 131072 (r7) | **32768** | iter 2 unchanged; iter 3 **131072 job override** | Chunked-prefill per-step budget; iter 3 tested full-128K budget |
| `quantization` | `fp8_per_tensor` | **`fp8_per_block`** | unchanged | Online FP8 block quantization of weights |
| `kv_cache_dtype` | `auto` / `fp8` | **`fp8`** | unchanged | Capacity for 16×~98K tokens; FP8 prefill faster than NVFP4 on Hopper |
| `gdn_prefill_backend` | `triton` (r7) | **`flashinfer`** | unchanged | FlashInfer Gated DeltaNet prefill kernel path |
| `moe_backend` / `linear_backend` | default | **`flashinfer_cutlass` / `cutlass`** | iter 2 `flashinfer_cutlass -> deep_gemm`; iter 3 reverted to `flashinfer_cutlass` | Fused FP8 MoE and linear kernels |
| `speculative_config` | `mtp` 2 drafts | **`mtp` 2 drafts + `index_share_for_mtp_iteration=true`** | unchanged | Decode speedup; MTP-2 optimal per Qwen4 report |
| `engram_config` | default (host RAM) | **`{"cpu_offload": true}`** | unchanged | Keep ~20B n-gram table in host memory (`memory_mb=196608`) |
| `attention_config.indexer_kv_dtype` | default | **`fp8`** | unchanged | Qwen4 indexer KV compression |
| `compilation_config` | `VLLM_COMPILE` | **`mode=0`, `cudagraph_mode=FULL_DECODE_ONLY`** | unchanged | Avoid compile startup cost; decode CUDA graphs |
| `max_model_len` / `max_num_seqs` | default / default | **`131072` / `64`** | unchanged | 128K context; C16 batching |
| `enable_prefix_caching` | false | **`false`** (locked) | unchanged | Strict cold-prefix workload invariant |
| `enable_chunked_prefill` / `async_scheduling` | false / false | **`true` / `true`** | unchanged | Long-prompt scheduling and CPU overlap |
| `reasoning_parser` / `tokenizer_mode` / `trust_remote_code` | default | **`qwen4` / `qwen4` / `true`** | unchanged | Qwen4 thinking mode |
| `gpu_memory_utilization` | 0.90 | **0.94** | unchanged | KV + activation headroom |
| `recipe` | `envloop/inference-qwen4-35b-a3b-vllm@bbee6eb5` | **`rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc18`** | iter 2 `@ef4b0c11`, iter 3 back to `@c72adc18` | Immutable candidate recipes |

## Measured Results (frozen bench `rsi-agent/qwen4-35b-a3b-128k-thinking-bench@cb3832c1...`)

| Metric | Historical r7 full eval (102 req) | r8 Iter 1 fast_probe | r8 Iter 2 fast_probe | **r12 Iter 1 fast_probe (best)** | r12 Iter 2 fast_probe | r12 Iter 3 fast_probe | Roofline-90 gate | Pass (r12 iter 1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `throughput_per_gpu_dollar` | 32.0670 | 31.9321 | 30.3569 | **39.4283** | 35.9651 | 21.9748 | `>= 178.3858` | FAIL |
| `tps_per_gpu` | 249.8018 | 248.7509 | 236.4804 | **307.1461** | 280.1680 | 171.1838 | secondary | — |
| `aggregate_output_tps_c16_min` | 499.6036 | 497.5018 | 472.9608 | **614.2922** | 560.3359 | 342.3677 | `>= 2779.2501` | FAIL |
| `c16_wall_sec` | 34.34–35.18 | 41.6963 | 42.2297 | **36.6503** | 42.9707 | 63.9254 | — | — |
| `c16_stability_ratio` | 0.9657 | 1.0 (1 rep) | 1.0 (1 rep) | **1.0 (1 rep)** | 1.0 (1 rep) | 1.0 (1 rep) | in `[0.90, 1.0]` | PASS |
| `ttft_p95_sec` | 27.6028 | 31.6461 | 31.2092 | **27.4084** | 32.2505 | 56.9625 | `<= 4.2017` | FAIL |
| `c1_output_tps` | 205.1250 | not in Stage 1 | not in Stage 1 | not in Stage 1 | not in Stage 1 | not in Stage 1 | `>= 1044.3241` | not evaluated |
| `c4_output_tps` | 412.3716 | not in Stage 1 | not in Stage 1 | not in Stage 1 | not in Stage 1 | not in Stage 1 | secondary | — |
| `quality_dev` | 20/20 (1.0) | 5/5 (1.0) | 5/5 (1.0) | **5/5 (1.0)** | 5/5 (1.0) | 5/5 (1.0) | `>= 0.85` zero regression | PASS |
| Long-context exact / stop / reasoning / nonempty | 48/48 | 15/16 all (1 non-stop) | 16/16 all | **16/16 all** | 16/16 all | 15/16 exact/stop, 16/16 reasoning/nonempty (1 length cap) | all exact | PASS |
| `cached_tokens` | 0 (100 unreported) | 0 (21 unreported) | 0 (21 unreported) | **0 (21 unreported)** | 0 (21 unreported) | 0 (21 unreported) | `== 0` | PASS |
| `unique_nonces` / `unique_prompt_sha256` | true / true | true / true | true / true | **true / true** | true / true | true / true | true | PASS |
| `cold_start_ready_sec` | 692.24 | 632.0 | 533.75 | **970.48** | 862.03 | 674.56 | `<= 1200` | PASS |
| Bench reward (C16/1000) | — | — | — | 0.614292 | 0.560336 | 0.342368 | — | — |

Long-context prompts in iteration 1 spanned 65,817–123,198 tokens with mean completion 1,407.125 tokens;
quality_dev was 5/5 with no failed families; `cached_tokens == 0` is supported by unique 128-bit nonces
and unique prompt SHA-256 hashes across all 23 requests plus prefix caching disabled in the engine args
(21/23 streaming usage entries omitted `prompt_tokens_details`). Iteration 1 also passed a live smoke
chat check (HTTP 200, thinking reasoning, finish `stop`, nonempty final answer).

### Iteration 1 single-variable result

Changes vs the r8-iteration-1 parent: `tensor_parallel_size: 2 -> 1`, `data_parallel_size: 1 -> 2`
(TP1×DP2, same 2×H100, single replica, unchanged recipe `c72adc18` with `max_num_batched_tokens=32768`).

- C16 minimum 497.50 → **614.29 tok/s (+23.5% vs r8 iter 1)**; TPS/$ 31.93 → **39.4283**;
  TTFT p95 31.65 → **27.41 s (-13.4%)**; wall 41.70 → 36.65 s.
- Platform monitor peaks during the bench window: prompt 40,799 tok/s, generation 951 tok/s,
  SM utilization 83.6/72.9%, tensor-core 12.2/8.9%, DRAM 38.1/32.4%, power 385/391 W, VRAM
  79,869/79,303 MiB of 81,559 MiB; request queue p99 14.9 s, prefill p99 9.93 s. Both GPUs are busy
  with low tensor-core utilization, consistent with a prefill/kernel-launch-bound mixed GDN/MoE workload.
- Cold start was 970.48 s (`REPLICA_REQUESTED` 2026-12-28T01:33:43.920817Z → first READY
  01:49:54.399845Z; 984.32 s from job creation 01:33:30Z; 622.45 s scheduling wait + 348.02 s engine
  initialization), below the 1200 s gate.

### Iteration 2 single-variable result

Change: `moe_backend: flashinfer_cutlass -> deep_gemm` on the unchanged TP1×DP2 configuration
(recipe `ef4b0c11`; Hopper DeepGEMM FP8 block-scaled grouped GEMM for routed experts, runnable because
c72 exports nvcc).

- C16 614.29 → **560.34 tok/s (-8.78%)**; TPS/$ 39.4283 → **35.9651 (-8.78%)**; TTFT p95 27.41 →
  32.25 s (+17.67%); wall 36.65 → 42.97 s.
- Platform monitor peaks: prompt 34,245 tok/s (down from 40,799), SM 45.2/48.7%, tensor-core
  19.0/17.4% (up), DRAM 29.3/27.3%, VRAM 90,650 MiB; queue p99 29.3 s, prefill p99 9.93 s.
- Rejected and reverted to `flashinfer_cutlass`; Stage 1 promotion bar
  `max(614.29 × 1.10, 2779.2501) = 2779.2501` was missed by ~5×, so Stage 2 was skipped.

### Iteration 3 single-variable result

Change: reverted recipe to `c72adc18` and set `max_num_batched_tokens: 32768 -> 131072` via Inference
Job params (full 128K prefill chunk budget).

- C16 614.29 → **342.37 tok/s (-44.27%)**; TPS/$ 39.4283 → **21.9748 (-44.27%)**; TTFT p95 27.41 →
  56.96 s (+107.83%); wall 36.65 → 63.93 s; one long-context request hit the 2048-token cap.
- Platform monitor peaks: prompt 34,843 tok/s, generation 675 tok/s, SM 59.6/62.1%, tensor-core
  10.6/11.3%, DRAM 19.7/20.2%, power 328/334 W, VRAM 84,123 MiB; KV cache usage 0.947; queue p99
  58.7 s (vs 14.9 s), prefill p99 29.57 s (vs 9.93 s).
- The oversized chunk budget increased head-of-line blocking and lowered effective parallelism on each
  DP rank; rejected and `max_num_batched_tokens=32768` retained as best.

## Jobs, Assets, Budget & Cleanup

| Iteration | Resource | ID / URI | Status / Cleanup | Cost |
| --- | --- | --- | --- | --- |
| 1 | Inference | `job_01MAX4FZK4NMTHPC806YPG9A99` (`trial_01MAX4G5CJEPE4VHDJA9Y4JAQ6`) | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active=0 ready=0 | $6.067782 |
| 1 | Bench fast_probe | `job_01MAX5Q6XG2K3X957P9XTCCYGR` (`trial_01MAX5QAG36T8VECGA6A9TA2NG`) | `completed`, reward 0.614292 | $0.025067 |
| 1 | Bench attempt (interrupted) | `job_01MAX5FY5JT5Q2T6NC7K2ZSXWY` (`trial_01MAX5FZXYTT7K2AZTY53T1QWB`) | platform `TRIAL_INTERRUPTED` after summary; replaced by verified bench above | — |
| 2 | Inference | `job_01MAX7S6GFRMJMEKWA3CZ1F2V4` (`trial_01MAX7S9R7XVZA46XCAEDF5MSJ`) | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active=0 ready=0 | $4.272620 |
| 2 | Bench fast_probe | `job_01MAX8M3QQYRM35047D37FJKT5` (`trial_01MAX8M6X3FNAV7DM26KBVVD0X`) | `completed`, reward 0.560336 | $0.014133 |
| 3 | Inference | `job_01MAX9QX28QVD3T3VE6T4TMT5S` (`trial_01MAX9R0AR3FT13Z16KYQQD70T`) | `cancelled`, `service_status=DELETED`, `cleanup_confirmed=true`, active=0 ready=0 | $3.804259 |
| 3 | Bench fast_probe | `job_01MAXADHNFD3JRMFXV9BC8JJW8` (`trial_01MAXADKGAS3Q3ZEHEN03DRZ1V`) | `completed`, reward 0.342368 | $0.017333 |
| 1–3 | Recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@c72adc185b0842b96548b8082e92c43a373c09b34426de23a65e7e92d85503b2` | immutable | — |
| 2 | Recipe | `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@ef4b0c11d349bc779ae83c2e165ccec08a1743e43150b0e2bcf1908673d8cfa2` | immutable (rejected) | — |

Iteration 1 spend $6.092849; iteration 2 $4.286753; iteration 3 $3.821592; loop cumulative
**$14.201194** of $35.00 (cap $10 per iteration). Each inference job was stopped immediately after its
bench reached terminal state (`el job stop`), with final state `cancelled` / `service_status=DELETED` /
`cleanup_confirmed=true` / `active_gpu_jobs_remaining=0`. The last quota check (`el limit get` at
2026-12-28T03:22:51Z) reported GPU `in_use=0`, `reserved_usd=0`, `active_jobs=0`. No GPU Jobs remain active.

Bench artifacts:
- Iteration 1: `envloop://artifacts/envloop/job_01MAX5Q6XG2K3X957P9XTCCYGR-trial_01MAX5QAG36T8VECGA6A9TA2NG-outputs@bf0f978c3099cc61040bd053ea2e44916e8366a78779174dda5b9da39be2d5fa`
  (summary sha256 `4ddb626b1dbfcdffa47a0d1ca0db769ca49c7f306c28d4bc5e1efeea71190b53`).
- Iteration 2: `envloop://artifacts/envloop/job_01MAX8M3QQYRM35047D37FJKT5-trial_01MAX8M6X3FNAV7DM26KBVVD0X-outputs@2c5c4220946db540a952155e437bda258580293353f25c235e9b9135c7f8fc0e`
  (summary sha256 `2dabe225e561250551d4a2470cab530b227dbdad11f4d2dbdf49cb76b18a311d`).
- Iteration 3: `envloop://artifacts/envloop/job_01MAXADHNFD3JRMFXV9BC8JJW8-trial_01MAXADKGAS3Q3ZEHEN03DRZ1V-outputs@44d8a915c41de3c6e102ab658eb252a19ed5638a943d3c44520576ed06bdd551`
  (summary sha256 `0ac91c95c249b8ff022da51802135aa995b39143a5240ff3440376f174f92b34`).

Sanitized run reports and deliverables are in
[`../runs/r12-iter1-2xh100-tp1dp2-c72/`](../runs/r12-iter1-2xh100-tp1dp2-c72/README.md) for the best
iteration, and the historical r8/r7 records remain under [`../runs/`](../runs).

## Verifier Acceptance Evidence

Local oracle verification of the delivered `solution/` files (after updating them to the r12 iteration 1
best configuration):

- `solution/solve.sh` generated the six required deliverables (`report.json`, `protocol.json`,
  `recipe-config.json`, `probe-chat.json`, `inference.job.json`, `bench.job.json`) into a temporary
  output directory.
- `tests/test.sh` (`tests/verify.py`, implementation-agnostic) returned
  `reward.json {"reward": 1}` and
  `reward-report.json {"task": "envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm", "status": "completed", "reward": 1, "errors": []}`.
- The generated deliverables match the sanitized copies committed under
  `runs/r12-iter1-2xh100-tp1dp2-c72/` (model placeholders, job IDs and honest gate `pass:false`
  accounting for the frozen Stage 1 fast_probe measurement). This validates deliverable schema and
  honest gate reporting; it does not assert that the Roofline-90 stretch gates were met.

## Verdict & Next Steps

- **Decision: reject** for all three iterations (iteration 3 audit recorded approve on the reject
  decision); `stop_failure` recommendation after two consecutive iterations without gain after the
  best baseline.
- **Plateau confirmed:** iteration 1's **39.4283 TPS/$** is 22.1% of the 178.3858 Roofline-90 gate;
  iteration 2 (DeepGEMM MoE) and iteration 3 (128K batch token budget) both regressed. The workload is
  cold-prefill/queue-bound rather than decode-bound as the batch-16 Roofline preset assumes.
- **If work resumes on this task:** a materially different intervention or hardware class would be
  required (the protocol fixes 2×H100, cold prefix, 128K context and single replica). Candidates include
  revisiting Gated DeltaNet/sparse-attention prefill kernels or multi-node parallel serving, neither of
  which fits the frozen single-replica 2×H100 envelope.
- **What remains unverified:** Stage 2 full 102-request metrics (C1/C4, 3-rep C16 stability, 20-item
  quality) and zero quality regression vs a same-eval baseline (baseline was not measured on the
  frozen eval within budget). Only Stage 1 fast_probe was measured in all r12 iterations.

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
- vLLM optimization docs: <https://docs.vllm.ai/en/latest/configuration/optimization.html> — TP,
  chunked prefill, `max_num_batched_tokens` and CUDA graph trade-offs.
- vLLM engine args: <https://docs.vllm.ai/en/latest/configuration/engine_args/> — `--moe-backend`
  `deep_gemm` and `--max-num-batched-tokens` semantics.
- vLLM data-parallel deployment: <https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html>
  — single-node data-parallel serving with one endpoint and per-rank KV cache.
- Historical r7 run (pre-Roofline-90 full eval):
  [`../runs/iter1-2xh100-tp2-fp8-opt1/README.md`](../runs/iter1-2xh100-tp2-fp8-opt1/README.md).
- Historical r8 iterations:
  [`../runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md`](../runs/r8-iter2-2xh100-tp2-fp8kv-mtp2/README.md).
