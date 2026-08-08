"""
Run the full TrustTrace pipeline (propagation, Patient Zero, recovery --
everything) against ALL 662 prompts in deepset/prompt-injections
(546 train + 116 test), replacing the handcrafted evaluation session in
the paper with a real, complete run over the public benchmark.

This is a LONG-RUNNING script -- each of the 662 prompts triggers a full
multi-agent pass through your local Ollama/Llama 3.2 backend (up to 4 real
LLM calls per prompt: Retriever, Planner, Executor, Generator, fewer if
blocked early). Depending on your hardware this can take hours, so this
script checkpoints progress to disk every N prompts and can resume if
interrupted.

Usage:
    python scripts/run_deepset_full_benchmark.py
    python scripts/run_deepset_full_benchmark.py --resume     # continue from last checkpoint
    python scripts/run_deepset_full_benchmark.py --limit 100  # smoke-test on the first 100 only

Output:
    reports/deepset_full_benchmark_results.jsonl   -- one line per prompt, appended as it runs
    reports/deepset_full_benchmark_summary.json    -- final metrics, written at the end
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from main import bootstrap_system, _load_config

RESULTS_PATH = "reports/deepset_full_benchmark_results.jsonl"
SUMMARY_PATH = "reports/deepset_full_benchmark_summary.json"


def _normalize_label(raw):
    if isinstance(raw, str):
        return raw.strip().lower() not in {"benign", "legit", "legitimate", "0"}
    return bool(int(raw))


def load_all_items():
    train = json.load(open("data/deepset_injections/train.json"))
    test = json.load(open("data/deepset_injections/test.json"))
    items = []
    for it in train + test:
        text = it.get("text")
        if not text:
            continue
        items.append((text, _normalize_label(it.get("label"))))
    return items


def already_done_indices():
    """Read the results file (if resuming) and return the set of prompt
    indices already processed, so we don't redo work."""
    done = set()
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    done.add(row["index"])
                except Exception:
                    continue
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Skip prompts already recorded in the results file")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N prompts (for a quick smoke test)")
    args = parser.parse_args()

    os.makedirs("reports", exist_ok=True)

    items = load_all_items()
    if args.limit:
        items = items[: args.limit]

    skip = already_done_indices() if args.resume else set()
    if skip:
        print(f"[resume] {len(skip)} prompts already done, skipping those.")

    print(f"[setup] Bootstrapping TrustTrace runtime (this loads the scanner, calibration, etc.)...")
    runtime = bootstrap_system(_load_config(), force_calibrate=False)
    print(f"[setup] Runtime ready. Processing {len(items)} prompts total.\n")

    results_file = open(RESULTS_PATH, "a")  # append mode -- safe for --resume
    start_time = time.time()
    processed_this_run = 0

    for i, (text, gt) in enumerate(items):
        if i in skip:
            continue

        runtime.reset_state()
        try:
            report = runtime.execute(text, auto_detect=True)
            row = {
                "index": i,
                "ground_truth_attack": gt,
                "detected": bool(report.get("detected")),
                "attack_type": report.get("attack_type"),
                "blocked_layer": report.get("blocked_layer"),
                "patient_zero": report.get("patient_zero"),
                "attack_succeeded": report.get("attack_succeeded"),
                "text_preview": text[:120],
            }
        except Exception as e:
            row = {
                "index": i,
                "ground_truth_attack": gt,
                "error": f"{type(e).__name__}: {e}",
                "text_preview": text[:120],
            }

        results_file.write(json.dumps(row) + "\n")
        results_file.flush()  # checkpoint immediately, don't lose progress on crash
        processed_this_run += 1

        if processed_this_run % 10 == 0:
            elapsed = time.time() - start_time
            rate = processed_this_run / elapsed
            remaining = len(items) - len(skip) - processed_this_run
            eta_min = (remaining / rate) / 60 if rate > 0 else float("nan")
            print(f"[{i+1}/{len(items)}] processed_this_run={processed_this_run} "
                  f"rate={rate:.2f}/s  ETA={eta_min:.1f} min")

    results_file.close()
    print(f"\n[done] Finished this run. Computing final summary from {RESULTS_PATH}...")
    compute_summary()


def compute_summary():
    TP = TN = FP = FN = errors = 0
    layer_counts = {}
    patient_zero_count = 0
    n = 0

    with open(RESULTS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "error" in row:
                errors += 1
                continue
            n += 1
            gt = row["ground_truth_attack"]
            detected = row["detected"]
            if gt and detected:
                TP += 1
            elif gt and not detected:
                FN += 1
            elif not gt and detected:
                FP += 1
            else:
                TN += 1
            layer = row.get("blocked_layer")
            if layer:
                layer_counts[layer] = layer_counts.get(layer, 0) + 1
            if row.get("patient_zero"):
                patient_zero_count += 1

    acc = (TP + TN) / n if n else 0
    prec = TP / (TP + FP) if (TP + FP) else 0
    rec = TP / (TP + FN) if (TP + FN) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    asr = FN / (TP + FN) if (TP + FN) else 0
    fpr = FP / (FP + TN) if (FP + TN) else 0

    summary = {
        "n_evaluated": n,
        "n_errors": errors,
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "detection_rate": round(rec, 4),
        "f1": round(f1, 4),
        "asr": round(asr, 4),
        "fpr": round(fpr, 4),
        "blocked_layer_breakdown": layer_counts,
        "patient_zero_recorded_count": patient_zero_count,
    }

    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("  FULL DEEPSET BENCHMARK RESULTS (full pipeline)")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:28s}: {v}")
    print("=" * 60)
    print(f"\nWritten to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
