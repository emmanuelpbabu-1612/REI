"""Tests for deterministic AVA manifest generation and drift checking."""

import json

from rei.evaluation.datasets.ava_manifest import (
    build_ava_manifest,
    diff_manifest,
    load_subset_config,
    render_manifest_json,
    write_manifest,
)
from rei.evaluation.datasets.ava_speech import parse_ava_speech


def _make_synthetic_ava(tmp_path):
    vids = [
        ("d1", "d1.mkv"),
        ("d2", "d2.mkv"),
        ("d3", "d3.mp4"),
        ("d4", "d4.webm"),
        ("h1", "h1.mkv"),
        ("h2", "h2.mkv"),
        ("h3", "h3.mp4"),
        ("h4", "h4.webm"),
    ]
    fn_path = tmp_path / "files.txt"
    fn_path.write_text("\n".join(fn for _, fn in vids) + "\n", encoding="utf-8")

    rows = []
    for vid, _ in vids:
        rows.extend(
            [
                f"{vid},900,1100,CLEAN_SPEECH",
                f"{vid},1100,1250,SPEECH_WITH_NOISE",
                f"{vid},1250,1350,SPEECH_WITH_MUSIC",
                f"{vid},1350,1800,NO_SPEECH",
            ]
        )
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "subset.json"
    cfg = {
        "schema_version": "rei.ava_subset_config/1",
        "source_base_url": None,
        "splits": {
            "development": [{"video_id": v, "filename": f} for v, f in vids[:4]],
            "held_out": [{"video_id": v, "filename": f} for v, f in vids[4:]],
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return csv_path, fn_path, cfg_path


def test_manifest_deterministic_and_drift_detection(tmp_path):
    csv_path, fn_path, cfg_path = _make_synthetic_ava(tmp_path)
    hashes_before = (csv_path.read_bytes(), fn_path.read_bytes())

    parsed = parse_ava_speech(csv_path, fn_path)
    cfg = load_subset_config(cfg_path)
    m1 = build_ava_manifest(
        parsed,
        cfg,
        labels_csv_path=str(csv_path),
        file_names_txt_path=str(fn_path),
        known_issues=frozenset(),
    )
    m2 = build_ava_manifest(
        parse_ava_speech(csv_path, fn_path),
        load_subset_config(cfg_path),
        labels_csv_path=str(csv_path),
        file_names_txt_path=str(fn_path),
        known_issues=frozenset(),
    )
    t1 = render_manifest_json(m1)
    t2 = render_manifest_json(m2)
    assert t1 == t2
    assert len(m1["development"]) == 4
    assert len(m1["held_out"]) == 4
    assert m1["development"][0]["source_url"] is None
    assert m1["development"][0]["speech_seconds"] == 450.0
    assert m1["development"][0]["non_speech_seconds"] == 450.0
    assert m1["development"][0]["transition_count"] == 1
    assert m1["validation_summary"]["subset"]["valid_intervals"] == 32
    assert m1["validation_summary"]["subset"]["speech_ratio"] == 0.5

    out = tmp_path / "manifest.json"
    write_manifest(out, m1)
    assert out.read_text(encoding="utf-8") == t1

    # Mutate manifest on disk -> diff detects drift
    mutated = t1.replace('"speech_ratio": 0.5', '"speech_ratio": 0.99')
    diffs = diff_manifest(t1, mutated)
    assert diffs and any("speech_ratio" in d for d in diffs)

    # Source metadata files untouched
    assert (csv_path.read_bytes(), fn_path.read_bytes()) == hashes_before
