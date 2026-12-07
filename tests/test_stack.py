"""Tests for imlo_stack.   Run from the submission folder:   python -m unittest discover -s tests -v

Synthetic tests run anywhere. The real-data test needs the local ProteinGym project folder (raw/ score archive,
results/ from scripts 13 and 25, scripts/25_fewshot_stack.py). It looks in $IMLO_PROTEINGYM_ROOT, else in the folder
that contains this submission folder, and is SKIPPED with a message if the files are absent.
"""
import importlib.util
import os
import subprocess
import sys
import unittest
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUB))
from imlo_stack import blom, dual_ridge, fit_predict, heldout_spearman, recommended_models, spearman  # noqa: E402

# the three smallest assays with n >= k + 50 at k = 48 (index = position in script 13's assay order)
REAL_ASSAYS = ["OPSD_HUMAN_Wan_2019", "B2L11_HUMAN_Dutta_2010_binding-Mcl-1", "KCNH2_HUMAN_Kozek_2020"]
K, R, LAM = 48, 20, 100.0


def project_root():
    env = os.environ.get("IMLO_PROTEINGYM_ROOT")
    return Path(env) if env else SUB.parent


class RealAssays(unittest.TestCase):
    """The stacker's held-out Spearman equals script 25's B2 for the same label draw (k = 48, lambda = 100)."""

    @classmethod
    def setUpClass(cls):
        root = project_root()
        need = [root / "raw" / "zero_shot_substitutions_scores.zip", root / "results" / "labelfree" / "per_assay_model_spearman.csv",
                root / "results" / "fewshot" / "per_assay_k48.csv", root / "scripts" / "25_fewshot_stack.py", root / "scripts" / "13_labelfree.py"]
        missing = [str(p) for p in need if not p.exists()]
        if missing:
            raise unittest.SkipTest("local ProteinGym data not found (set IMLO_PROTEINGYM_ROOT); missing: " + "; ".join(missing))
        cls.root = root
        sp = pd.read_csv(root / "results" / "labelfree" / "per_assay_model_spearman.csv", index_col=0, float_precision="round_trip")
        cls.order = list(sp.index); cls.models = list(sp.columns)
        cls.b2 = pd.read_csv(root / "results" / "fewshot" / "per_assay_k48.csv", float_precision="round_trip").set_index("DMS_id")["B2"]
        sys.dont_write_bytecode = True  # importing scripts 25 and 13 must not leave __pycache__ in the project
        argv = sys.argv; sys.argv = [argv[0], str(root)]  # script 25 reads the project root from argv at import
        try:
            spec = importlib.util.spec_from_file_location("fewshot25_ref", root / "scripts" / "25_fewshot_stack.py")
            cls.s25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.s25)
        finally:
            sys.argv = argv
        assert cls.s25.MODELS == cls.models

    def test_matches_script25_b2(self):
        s25 = self.s25; li = int(np.argmin(np.abs(s25.LAMS - LAM)))
        for name in REAL_ASSAYS:
            with self.subTest(assay=name):
                i = self.order.index(name)
                with zipfile.ZipFile(self.root / "raw" / "zero_shot_substitutions_scores.zip") as z:
                    d = pd.read_csv(z.open(name + ".csv"))
                scores = d.set_index("mutant"); truth = scores["DMS_score"]
                _, Z, y, *_ = s25.load(name); n = len(y)
                self.assertTrue(np.array_equal(y, truth.to_numpy(float)))
                rng = np.random.default_rng([0, i, K]); ours, ref = [], []
                for _ in range(R):
                    S = rng.choice(n, K, replace=False)
                    # script 25 B2 for this draw, using script 25's own functions
                    H = np.ones(n, bool); H[S] = False
                    p25 = Z @ s25.dual_ridge(Z[S], s25.blom(y[S]))[:, li]
                    ref.append(0.0 if np.ptp(p25[H]) == 0 else float(s25.spearman_cols(p25[H][:, None], y[H])[0]))
                    # the packaged stacker
                    labels = pd.Series(y[S], index=scores.index[S])
                    pred, _ = fit_predict(scores, labels, lam=LAM, models=self.models)
                    held = pred.index[~pred["labeled"].to_numpy()]
                    self.assertEqual(len(held), n - K)
                    self.assertTrue(set(held).isdisjoint(labels.index))           # labeled variants never held out
                    self.assertEqual(set(held), set(scores.index[H]))
                    ours.append(heldout_spearman(pred, truth))
                np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-6)
                self.assertAlmostEqual(float(np.mean(ours)), float(self.b2[name]), delta=1e-6)  # script 25 per-assay B2, mean of 20 draws


class Synthetic(unittest.TestCase):
    def test_recovers_planted_weighting(self):
        rng = np.random.default_rng(0); n, k = 3000, 600
        X = rng.normal(size=(n, 4)) * [1.0, 5.0, 0.2, 2.0] + [0, 3, -1, 10]     # arbitrary scales and offsets: z-scoring removes them
        Zt = (X - X.mean(0)) / X.std(0)
        w_true = np.array([3.0, 1.0, 0.0, -2.0])
        y = Zt @ w_true + 0.1 * rng.normal(size=n)
        ids = pd.Index([f"v{i}" for i in range(n)])
        scores = pd.DataFrame(X, index=ids, columns=["m1", "m2", "m3", "m4"])
        S = rng.choice(n, k, replace=False)
        pred, w = fit_predict(scores, pd.Series(y[S], index=ids[S]), lam=1.0)
        cos = w.to_numpy() @ w_true / np.linalg.norm(w.to_numpy()) / np.linalg.norm(w_true)
        self.assertGreater(cos, 0.995)
        self.assertLess(abs(w["m3"]) / np.abs(w.to_numpy()).max(), 0.05)
        self.assertGreater(heldout_spearman(pred, pd.Series(y, index=ids)), 0.98)

    def test_labeled_never_in_heldout(self):
        rng = np.random.default_rng(1); n, k = 300, 24
        ids = pd.Index([f"v{i}" for i in range(n)])
        scores = pd.DataFrame(rng.normal(size=(n, 3)), index=ids, columns=list("abc"))
        truth = pd.Series(scores.sum(axis=1) + rng.normal(size=n), index=ids)
        S = rng.choice(n, k, replace=False)
        pred, _ = fit_predict(scores, truth.iloc[S])
        self.assertEqual(int(pred["labeled"].sum()), k)
        self.assertTrue(set(pred.index[~pred["labeled"]]).isdisjoint(ids[S]))
        t2 = truth.copy(); t2.iloc[S] = 1e6 * rng.normal(size=k)      # corrupting labeled truth must not change the held-out score
        self.assertEqual(heldout_spearman(pred, truth), heldout_spearman(pred, t2))

    def test_dual_equals_primal_ridge(self):
        rng = np.random.default_rng(2); F = rng.normal(size=(30, 8)); t = rng.normal(size=30)
        Fc, tc = F - F.mean(0), t - t.mean()
        w_primal = np.linalg.solve(Fc.T @ Fc + 100.0 * np.eye(8), Fc.T @ tc)
        np.testing.assert_allclose(dual_ridge(F, t, 100.0), w_primal, atol=1e-12)

    def test_blom_and_spearman(self):
        q = 0.8694237732888861  # Phi^-1((3 - 0.375) / (3 + 0.25))
        np.testing.assert_allclose(blom(np.array([3.0, 1.0, 2.0])), [q, -q, 0.0], atol=1e-12)
        self.assertEqual(spearman(np.ones(5), np.arange(5)), 0.0)
        self.assertAlmostEqual(spearman(np.arange(5.0), -np.arange(5.0)), -1.0)

    def test_input_errors(self):
        scores = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 1, 4, 3]}, index=list("wxyz"))
        with self.assertRaises(ValueError):
            fit_predict(scores, pd.Series([1.0, 2.0], index=["w", "q"]))     # unknown id
        with self.assertRaises(ValueError):
            fit_predict(scores, pd.Series([1.0], index=["w"]))               # k < 2
        bad = scores.copy(); bad.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_predict(bad, pd.Series([1.0, 2.0], index=["w", "x"]))

    def test_cli_on_example(self):
        ex = SUB / "examples"
        subprocess.run([sys.executable, str(ex / "synthetic_example.py")], check=True, capture_output=True)
        out = ex / "synthetic_predictions.csv"
        r = subprocess.run([sys.executable, "-m", "imlo_stack", "--scores", str(ex / "synthetic_scores.csv"), "--labels",
                            str(ex / "synthetic_labels.csv"), "--out", str(out)], cwd=SUB, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        p = pd.read_csv(out)
        self.assertEqual(len(p), 400); self.assertEqual(int(p["labeled"].sum()), 32); self.assertEqual(int(p["rank"].min()), 1)

    def test_recommended_models_is_flagged_exploratory(self):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            m = recommended_models()
        self.assertTrue(any("EXPLORATORY" in str(x.message) for x in wl))
        self.assertEqual(len(m), 5); self.assertEqual(m[0], "VenusREM")


if __name__ == "__main__":
    unittest.main()
