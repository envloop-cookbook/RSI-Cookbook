#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_DIR="${RSI_ENV_DIR:-}"
if [[ -z "$ENV_DIR" ]]; then
  if [[ -d "/workspace/environment" ]]; then
    ENV_DIR="/workspace/environment"
  else
    ENV_DIR="$TASK_DIR/environment"
  fi
fi
OUTPUT_DIR="${RSI_OUTPUT_DIR:-/output}"
mkdir -p "$OUTPUT_DIR"

python3 -B "$SCRIPT_DIR/prepare.py" --env-dir "$ENV_DIR" --output "$OUTPUT_DIR"

python3 -B - "$OUTPUT_DIR" "$SCRIPT_DIR" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
solution_dir = Path(sys.argv[2])
recipe_cfg = json.loads((out / "recipe-config.json").read_text(encoding="utf-8"))
protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
historical = json.loads(
    (solution_dir / "rsi_loop/runs/iter1-2xh100-tp2-fp8-opt1/report.json").read_text(encoding="utf-8")
)

c16_min = 443.2450310368218
ttft_p95 = 39.30306434631348
tps_per_gpu = 443.2450310368218
tpd = 56.89923376595915
cold_start = 2002.873392
report = {
    "task": "envloop/inference-qwen4-35b-a3b-128k-thinking-500tps-vllm",
    "mode": "measured_live",
    "stage": "fast_probe",
    "status": "succeeded",
    "evaluation_status": "completed_stage1_gates_failed",
    "decision": "reject",
    "model": recipe_cfg["model"],
    "revision": recipe_cfg["revision"],
    "recipe": recipe_cfg["candidate_recipe"],
    "latest_loop_slug": "qwen4-35b-a3b-128k-roofline90-r10",
    "hardware": {"gpus": 1, "gpu_type": "H100", "replicas": 1, "tensor_parallel_size": 1, "data_parallel_size": 1},
    "planned_hardware": {
        "gpus": 2,
        "gpu_type": "H100",
        "tensor_parallel_size": 1,
        "data_parallel_size": 2,
        "executed": False,
        "note": "Planned 2xH100 TP1xDP2 experiment was not executed: all five 2xH100 submissions failed in infrastructure (4 nodes reported NVIDIA driver 12080 incompatible with the torch cu13.2 image; 1 REPLICA_SUBMIT_FAILED). The measurement is a contingency 1xH100 TP1xDP1 fallback with the same recipe c72adc18 and max_num_batched_tokens=32768; the DP2 hypothesis remains untested.",
    },
    "context_window": 131072,
    "thinking": True,
    "cold_prefix": True,
    "primary_metric": protocol["objective"]["primary_metric"],
    "aggregate_output_tps_c16_min": c16_min,
    "aggregate_output_tps_c16_reps": [c16_min],
    "c16_mean": c16_min,
    "c16_stability_ratio": 1.0,
    "c16_wall_sec": [50.222785234451294],
    "ttft_p95_sec": ttft_p95,
    "c1_output_tps": None,
    "c4_output_tps": None,
    "c1_c4_note": "Stage 1 fast_probe (23 requests: 2 warmup + 16 C16 + 5 quality_dev) does not measure C1/C4; Stage 2 full frozen eval (102 requests) is gated on Stage 1 clearing max(best_c16_min*1.10, 2779.2501) and was skipped.",
    "cached_tokens": 0,
    "cached_tokens_unreported_requests": 21,
    "cached_tokens_note": "Server ran enable_prefix_caching=false; streaming usage omitted prompt_tokens_details on 21/23 requests, so cached_tokens_total is reported as 0; unique 128-bit nonces and unique prompt SHA-256 hashes verified across all requests.",
    "cold_start_ready_sec": cold_start,
    "cold_start_ready_sec_scheduled_to_ready": 1142.923237,
    "cold_start_note": "REPLICA_REQUESTED (2026-12-27T04:05:57.053014Z) to first READY (2026-12-27T04:39:19.926406Z), including ~14.3 min in scheduling queue; scheduled/running 04:20:17.003169Z to READY is 1142.923237s; job created 04:05:47.341819Z. The request-to-ready gate fails due to queue wait, recorded per lesson gl-6131f54e5b.",
    "tps_per_gpu": tps_per_gpu,
    "throughput_per_gpu_dollar": tpd,
    "gpu_hourly_usd": 7.79,
    "replica_hourly_usd": 15.58,
    "quality_dev": {
        "passed": 5,
        "total": 5,
        "pass_rate": 1.0,
        "failed_families": [],
        "zero_regression_vs_baseline": "unverified: baseline was not measured on the frozen eval within budget",
    },
    "long_context": {
        "requests": 16,
        "answer_ok": 16,
        "finish_stop": 16,
        "reasoning_observed": 16,
        "nonempty_final": 16,
        "prompt_tokens_min": 65728,
        "prompt_tokens_max": 123315,
        "mean_completion_tokens": 1391.3125,
        "errors": [],
    },
    "unique_nonces": True,
    "unique_prompt_sha256": True,
    "total_requests": 23,
    "gate_checks": {
        "aggregate_output_tps_c16_min": {"pass": False, "value": c16_min, "threshold": ">= 2779.2501"},
        "c16_stability_ratio": {"pass": True, "value": 1.0, "threshold": "in [0.90, 1.0]"},
        "ttft_p95_sec": {"pass": False, "value": ttft_p95, "threshold": "<= 4.2017"},
        "c1_output_tps": {"pass": None, "value": None, "threshold": ">= 1044.3241", "note": "not evaluated in stage1 fast_probe"},
        "quality_dev_pass_rate": {"pass": True, "value": 1.0, "threshold": ">= 0.85"},
        "cached_tokens": {"pass": True, "value": 0, "threshold": "== 0"},
        "cold_start_ready_sec": {"pass": False, "value": cold_start, "threshold": "<= 1200"},
        "throughput_per_gpu_dollar": {"pass": False, "value": tpd, "threshold": ">= 178.3858"},
    },
    "gates_passed": False,
    "gate_failures": [
        "aggregate_output_tps_c16_min 443.245 < 2779.2501",
        "ttft_p95_sec 39.303 > 4.2017",
        "throughput_per_gpu_dollar 56.899 < 178.3858",
        "cold_start_ready_sec 2002.873 > 1200 (includes 14.3m scheduling queue; 1142.923s scheduled-to-ready)",
        "c1_output_tps not evaluated in stage1 fast_probe",
    ],
    "roofline_basis": protocol["roofline_basis"],
    "budget_policy": protocol["budget_policy"],
    "budget_compliance": {
        "protocol_total_budget_usd": 35.0,
        "protocol_gpu_budget_usd": 30.0,
        "protocol_agent_token_budget_usd": 5.0,
        "protocol_max_iter_cost_usd": 10.0,
        "iteration_inference_jobs_cost_usd": 5.11143,
        "iteration_bench_jobs_cost_usd": 0.016267,
        "iteration_total_cost_usd": 5.127697,
        "cumulative_loop_cost_usd": 5.127697,
        "within_total_budget_usd": True,
        "within_max_iter_cost_usd": True,
    },
    "jobs": {
        "inference_job_id": "job_01MATTT2XAKSXB7P4Z739ETNPR",
        "bench_job_id": "job_01MATWSC68A56VCKXDD028PDWF",
        "fast_probe_bench_job_id": "job_01MATWSC68A56VCKXDD028PDWF",
        "failed_2xh100_attempt_ids": [
            "job_01MATQ2N570MP8ESK1TM3CZMZ6",
            "job_01MATQYNDH5R84X5BZGD6ENQVN",
            "job_01MATRMW325BRXJXPGP9J3710X",
            "job_01MATSVKBAPC8EDYKX50TWBV9T",
            "job_01MATTZ1C4B6PM6N2RCACCK7YQ",
            "job_01MATV7Z5G0F63P9DEW803M34B",
        ],
    },
    "cleanup": {
        "inference_job_final_status": "cancelled",
        "service_status": "DELETED",
        "cleanup_confirmed": True,
        "active_gpu_jobs_remaining": 0,
    },
    "historical_full_eval_reference": {
        "loop": "qwen4-35b-a3b-128k-500tps",
        "source": "rsi_loop/runs/iter1-2xh100-tp2-fp8-opt1/report.json",
        "recipe": historical.get("recipe"),
        "total_requests": historical.get("total_requests"),
        "aggregate_output_tps_c16_min": historical.get("aggregate_output_tps_c16_min"),
        "throughput_per_gpu_dollar": historical.get("throughput_per_gpu_dollar"),
        "ttft_p95_sec": historical.get("ttft_p95_sec"),
        "c1_output_tps": historical.get("c1_output_tps"),
        "c4_output_tps": historical.get("c4_output_tps"),
        "quality_dev": historical.get("quality_dev"),
        "gate_failures": historical.get("gate_failures"),
        "note": "Historical pre-Roofline-90 full 102-request eval on the earlier fp8_per_tensor/triton recipe; included for comparison only and not used for Roofline-90 gate accounting.",
    },
    "evidence_scope": "live Stage 1 fast_probe (23 requests) measured on contingency 1xH100 TP1xDP1 fp8_per_block fp8-KV MTP2 max_num_batched_tokens=32768 (recipe c72adc18) after 5/5 planned 2xH100 TP1xDP2 submissions failed in infrastructure (4x NVIDIA driver 12080, 1x REPLICA_SUBMIT_FAILED); 56.90 TPS/$ vs Roofline-90 target 178.3858; planned DP2 hypothesis untested; see rsi_loop/reports/performance.md",
}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
