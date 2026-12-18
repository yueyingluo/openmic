"""Integrity and schema tests for CSW's controllable TTS delivery study."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import py_compile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO_ROOT / "experiments" / "csw_delivery_study"
RESULTS_DIR = STUDY_DIR / "results"


class TestCSWDeliveryStudy(unittest.TestCase):
    def test_scripts_compile(self) -> None:
        scripts = sorted(STUDY_DIR.glob("*.py"))
        self.assertGreaterEqual(len(scripts), 6)
        with tempfile.TemporaryDirectory() as tmpdir:
            for script in scripts:
                cfile = Path(tmpdir) / f"{script.stem}.pyc"
                py_compile.compile(str(script), cfile=str(cfile), doraise=True)

    def test_stimuli_matrix(self) -> None:
        stimuli_path = STUDY_DIR / "stimuli.json"
        data = json.loads(stimuli_path.read_text(encoding="utf-8"))

        study1 = data["study1_accent_x_content"]
        self.assertEqual(len(study1), 12)
        cats = [item["category"] for item in study1]
        self.assertEqual(cats.count("personal_roast"), 6)
        self.assertEqual(cats.count("phonetic_pun"), 6)

        study2 = data["study2_personal_framing"]
        self.assertEqual(len(study2), 8)

        study3 = data["study3_pun_priming"]
        self.assertEqual(len(study3), 6)

        study4 = data["study4_real_openmic"]
        self.assertEqual(len(study4), 10)

        total_texts = len(study1) + 2 * len(study2) + 2 * len(study3) + len(study4)
        self.assertEqual(total_texts, 50)

    def test_results_artifacts_consistency(self) -> None:
        manifest_rows = [
            json.loads(line)
            for line in (RESULTS_DIR / "manifest_all.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(manifest_rows), 390)
        self.assertEqual({int(r["seed"]) for r in manifest_rows}, {101, 202, 303})

        study_counts: dict[str, int] = {}
        for r in manifest_rows:
            s = r["study"]
            study_counts[s] = study_counts.get(s, 0) + 1
        self.assertEqual(
            study_counts,
            {"study1": 216, "study2": 48, "study3": 36, "study4": 90},
        )
        manifest_ids = {r["clip_id"] for r in manifest_rows}
        self.assertEqual(len(manifest_ids), 390)

        with (RESULTS_DIR / "objective_metrics_all.csv").open(encoding="utf-8", newline="") as fh:
            obj_rows = list(csv.DictReader(fh))
        self.assertEqual(len(obj_rows), 390)
        self.assertEqual({r["clip_id"] for r in obj_rows}, manifest_ids)

        proxy_rows = [
            json.loads(line)
            for line in (RESULTS_DIR / "proxy_scores_all.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        text_rows = [r for r in proxy_rows if r.get("kind") == "text"]
        audio_rows = [r for r in proxy_rows if r.get("kind") == "audio"]
        self.assertEqual(len(text_rows), 50)
        self.assertEqual(len(audio_rows), 390)
        self.assertEqual({r["clip_id"] for r in audio_rows}, manifest_ids)

        for rec in proxy_rows:
            self.assertNotIn("/home/", str(rec.get("model", "")))
            if rec["kind"] == "text":
                t_val = float(rec["T"])
                self.assertTrue(1.0 <= t_val <= 5.0)
                self.assertTrue(math.isclose(sum(rec["probs_T"]), 1.0, abs_tol=1e-2))
            else:
                for dim in ("H", "D", "clarity", "pause_fit", "accent_naturalness"):
                    val = float(rec[dim])
                    self.assertTrue(1.0 <= val <= 5.0)
                    self.assertTrue(math.isclose(sum(rec["probs"][dim]), 1.0, abs_tol=1e-2))

        summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["synthetic_demo"])
        self.assertEqual(summary["n_rows"], 390)
        self.assertTrue(summary["has_proxy_scores"])

        tables_md = RESULTS_DIR / "summary_tables.md"
        self.assertTrue(tables_md.is_file())
        self.assertGreater(tables_md.stat().st_size, 1000)

        figs_dir = RESULTS_DIR / "figures"
        for stem in (
            "fig1_accent_x_content",
            "fig2_delivery_ablation",
            "fig3_framing_and_priming",
            "fig4_openmic_real_scripts",
        ):
            for ext in ("png", "pdf"):
                p = figs_dir / f"{stem}.{ext}"
                self.assertTrue(p.is_file(), f"Missing {p}")
                self.assertGreater(p.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
