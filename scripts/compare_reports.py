"""Compare two canonical REI evaluation report JSON files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rei.evaluation.reporting import report_fingerprint


def _primary_entry(report: dict, idx: int = 0) -> tuple[dict, dict]:
    eng = report["engines"][idx]
    chash = eng["config_hash"]
    ckey = report["runtime"].get("primary_collar_key", "0")
    pooled = report["pooled"][chash][ckey]
    cond = (report.get("per_condition") or {}).get(chash, {}).get(ckey)
    return pooled, cond or {}


def compare_reports(report_a: dict, report_b: dict) -> dict:
    fp_a = report_fingerprint(report_a)
    fp_b = report_fingerprint(report_b)
    pa, ca = _primary_entry(report_a)
    pb, cb = _primary_entry(report_b)

    ma = pa["metrics"]
    mb = pb["metrics"]
    metric_deltas = {}
    for key in ("precision", "recall", "f1", "fpr", "accuracy", "balanced_accuracy", "hter", "mcc"):
        va, vb = ma.get(key), mb.get(key)
        metric_deltas[key] = {
            "a": va,
            "b": vb,
            "delta_b_minus_a": (vb - va) if (va is not None and vb is not None) else None,
        }

    cond_deltas = {}
    for label in ("CLEAN_SPEECH", "SPEECH_WITH_NOISE", "SPEECH_WITH_MUSIC", "NO_SPEECH"):
        if label in ca and label in cb:
            field = "fpr" if label == "NO_SPEECH" else "recall"
            va, vb = ca[label].get(field), cb[label].get(field)
            cond_deltas[label] = {
                "metric": field,
                "a": va,
                "b": vb,
                "delta_b_minus_a": (vb - va) if (va is not None and vb is not None) else None,
            }

    return {
        "fingerprint_a": fp_a,
        "fingerprint_b": fp_b,
        "fingerprints_equal": fp_a == fp_b,
        "config_a": report_a["engines"][0]["config"],
        "config_b": report_b["engines"][0]["config"],
        "pooled_deltas": metric_deltas,
        "condition_deltas": cond_deltas,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two rei.eval.report/1 JSON files.")
    parser.add_argument("report_a", type=Path)
    parser.add_argument("report_b", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    ra = json.loads(args.report_a.read_text(encoding="utf-8"))
    rb = json.loads(args.report_b.read_text(encoding="utf-8"))
    diff = compare_reports(ra, rb)

    if args.json:
        print(json.dumps(diff, indent=2, allow_nan=False))
        return 0

    print(f"Report A: {args.report_a} (fp={diff['fingerprint_a'][:12]})")
    print(f"Report B: {args.report_b} (fp={diff['fingerprint_b'][:12]})")
    print(f"Fingerprints equal: {diff['fingerprints_equal']}")
    print()
    print(f"{'Metric':<18} {'A':>10} {'B':>10} {'B - A':>10}")
    print("-" * 52)
    for k, d in diff["pooled_deltas"].items():
        a_s = "—" if d["a"] is None else f"{d['a']:.4f}"
        b_s = "—" if d["b"] is None else f"{d['b']:.4f}"
        del_s = "—" if d["delta_b_minus_a"] is None else f"{d['delta_b_minus_a']:+.4f}"
        print(f"{k:<18} {a_s:>10} {b_s:>10} {del_s:>10}")
    if diff["condition_deltas"]:
        print()
        print("PER-CONDITION DELTAS")
        for lbl, d in diff["condition_deltas"].items():
            a_s = "—" if d["a"] is None else f"{d['a']:.4f}"
            b_s = "—" if d["b"] is None else f"{d['b']:.4f}"
            del_s = "—" if d["delta_b_minus_a"] is None else f"{d['delta_b_minus_a']:+.4f}"
            print(f"{lbl:<18} {a_s:>10} {b_s:>10} {del_s:>10}  ({d['metric']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
