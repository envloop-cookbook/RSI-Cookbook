# r13 Iteration 5 — MTP-3 attempt (unmeasured startup failure)

- **Loop**: `qwen4-35b-a3b-128k-roofline90-r13` · **Target layer**: `layer_inference_serving` · **Primary metric**: `throughput_per_gpu_dollar`
- **Decision**: no measured result (startup failure; `abort_iteration` blocked by unverified submission ledger row)
- **Candidate recipe**: `envloop://recipes/rsi-agent/qwen4-35b-a3b-128k-thinking-vllm@57f245ff554ae35e914d646649a5829b185ba1afd815549740705cfcd1eb5985` (commit `785adc99049b2b481cb4ace7acf64c471d25bb7d`)

## Planned Change

| Parameter / Change | Previous (iteration 1/4 baseline) | Candidate (iteration 5) | Purpose |
| --- | --- | --- | --- |
| `speculative_config.num_speculative_tokens` | `2` | `3` | Test official Qwen4 vLLM recipe MTP-3 draft depth against the profiled decode tail on top of the restored FP8 KV baseline. |
| `kv_cache_dtype` | `nvfp4` (iteration 4) | `fp8` | Revert the rejected iteration 4 NVFP4 KV slowdown and restore the same-hardware best-known FP8 baseline. |
| all other engine arguments | iteration 1 baseline | unchanged | Keep the change isolated. |

## Execution & Failure Evidence

- Inference job `job_01MAYRK0VGND5B8VMM4GAX208A` (`trial_01MAYRK41WQPFGKB6W7WA31N0J`) was submitted at 16:43:55Z with request id `r13-i5-mtp3-1x-a-1` on 1× H100 TP1×DP1 (the only placement class available in this loop; frozen target is 2× H100 SXM).
- It queued from 16:44:06Z to 16:57:23Z (~13.5 min), then spent ~9 min in model registry Xet prefetch (2 shards/7.68 GB at 240 s; 10/38.40 GB at 480 s; 15/55.48 GB at 540–570 s of 30 shards) without reaching READY.
- To protect the $20 loop budget, the operator requested stop at 17:06:30Z. The job reached terminal `cancelled` / `service_status=DELETED` at 17:09:27Z with `cleanup_confirmed=true`, replicas active 0 / ready 0, allocation released, and platform failure code `502506 REPLICA_START_FAILED` (phase provisioning).
- **Spend**: $0.00 (`cost.complete=true`, `gpu_usd=0`, `total_usd=0`).
- **No bench Job was submitted and no monitor metrics were collected.** No `throughput_per_gpu_dollar`, quality, long-context, or cold-start measurement exists for iteration 5; no `report.json` or `benchmark-summary.json` is produced for this run.
- Iteration 5 also exceeded no spend but did not produce a measurable result. The local `abort_iteration` tool refused because ledger line 180 recorded the submit invocation with an incomplete receipt (`submission_receipt complete=false`, no `submission_acceptance`). Public `el loop reconcile` with an `operator_attested` proposal returned HTTP 403 `RSI_RECONCILIATION_FORBIDDEN` because only a personal project administrator — not the workspace service account — can submit historical exceptions. The ledger was not edited.

## Files

- `attempt-summary.json` — sanitized timeline, terminal state, cleanup and $0 spend evidence
- `inference.job.json` — sanitized submitted job spec (no bench spec exists)
- `recipe-config.json` — MTP-3 engine configuration snapshot (not measured)
- `protocol.json` — frozen protocol snapshot
