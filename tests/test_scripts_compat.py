"""CLI backward-compatibility and exit-code tests for evaluation scripts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

BASELINE_COUNTS = Path("data/local/baseline_m2/baseline_counts.json")


def test_evaluate_vad_ava_audio_not_extracted_message():
    proc = subprocess.run(
        [sys.executable, "scripts/evaluate_vad.py", "--dataset", "ava"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "ava_prepare.py extract" in proc.stderr or "missing in data/processed/ava_speech" in proc.stderr


@pytest.mark.realdata
def test_scripts_reproduce_golden_baseline_exactly(tmp_path):
    if not BASELINE_COUNTS.exists() or not Path("data/processed/fsdd_eval").exists():
        pytest.skip("Golden baseline or FSDD data not present locally.")

    baseline = json.loads(BASELINE_COUNTS.read_text(encoding="utf-8"))

    eval_out = tmp_path / "eval.json"
    p1 = subprocess.run(
        [sys.executable, "scripts/evaluate_vad.py", "--json-output", str(eval_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    got_eval = json.loads(eval_out.read_text(encoding="utf-8"))
    exp_eval = baseline["evaluate_vad"]

    assert set(got_eval.keys()) == set(exp_eval.keys())
    for eng in exp_eval:
        for clip in exp_eval[eng]:
            gm = got_eval[eng][clip]["metrics"]
            em = exp_eval[eng][clip]["metrics"]
            for k in ("tp", "fp", "fn", "tn"):
                assert gm[k] == em[k]
            for k in ("precision", "recall", "f1", "false_positive_rate", "accuracy"):
                assert gm[k] == pytest.approx(em[k], abs=1e-12)

    exp_out = tmp_path / "exp.json"
    p2 = subprocess.run(
        [sys.executable, "scripts/experiment_vad.py", "--json-output", str(exp_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    got_exp = json.loads(exp_out.read_text(encoding="utf-8"))
    exp_exp = baseline["experiment_vad"]
    assert len(got_exp["results"]) == len(exp_exp["results"])
    for gr, er in zip(got_exp["results"], exp_exp["results"]):
        assert gr["configuration"] == er["configuration"]
        for k in ("tp", "fp", "fn", "tn"):
            assert gr["combined"][k] == er["combined"][k]
        for k in ("precision", "recall", "f1", "false_positive_rate", "accuracy"):
            assert gr["combined"][k] == pytest.approx(er["combined"][k], abs=1e-12)
