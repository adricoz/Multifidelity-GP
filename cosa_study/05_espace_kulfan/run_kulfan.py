"""
The current version of the search (cosa_study/04_reutilisation_profil/run_reprise.py, same command line, every
argument forwarded) on the 10-weight Kulfan space of espace_kulfan.py instead of the 10 PCA scores: run_real_ego's
load_search_space is replaced by espace_kulfan.load_search_space (family, pca, z_current = 0), nothing else changes
(conditions, budget, levels, fixed point, effort-model seed sampled by rejection in the acceptable space, EGO with the
acceptability as known constraint).

Reference run: run_reprise's (runs/2026-12-23_1853_c9_v2_s0), read through reference_view/ (byte copies of its
config.json and data/evaluations.csv, checked at every start): run_real_ego asserts that the reference's
results/best_section.json started from z_current in ITS PCA scores (run_real_ego.py line 220), a statement that has no
meaning in the Kulfan coordinates (start z = 0); the view has no best_section.json, so that check is skipped. Every
other value read from the reference is the same.

After the run: <run>/kulfan_space.json (bounds, the three conditions, confidence threshold, E shape, Intens 5 + 5
weights, acceptability-test counters and seconds, the reference actually meant).
Box half-width: environment variable KULFAN_HALF_WIDTH (default espace_kulfan.HALF_WIDTH = 1.0), recorded there.
Judge: judge_kulfan.py (judge_run.py decodes scores through the PCA otherwise).

Usage (any folder; the run works from cosa/):
  ..\\..\\.venv-mds\\Scripts\\python run_kulfan.py --case L --n-top-speeds 2 --no-memory
      --search-profile profiles/profile_v5.json --seed 0 --workers 3 --vpp-workers 0 --time-limit-min 360
      --budget-s 6181.614 --name kf_M_s0 --max-refit-size 3500
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "04_reutilisation_profil"))
import espace_kulfan as ek  # noqa: E402
import run_reprise as rr  # noqa: E402  (imports run_real_ego as rr.rre, puts cosa and mfego on sys.path)
from src.run_dir import RUNS  # noqa: E402

VIEW = HERE / "reference_view"
VIEW_ARG = "../cosa_study/05_espace_kulfan/reference_view"       # relative to cosa/, as --reference-run
VIEW_FILES = ("config.json", "data/evaluations.csv")


def reference_view() -> None:
    """reference_view/: byte copies of the reference's files run_reprise and run_real_ego read (module docstring)."""
    for name in VIEW_FILES:
        source, target = rr.COSA / rr.REFERENCE / name, VIEW / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if target.read_bytes() != source.read_bytes():
            raise SystemExit(f"{target} differs from {source}")
    assert (rr.COSA / VIEW_ARG).resolve() == VIEW.resolve() and not (VIEW / "results").exists()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--reference-run" in argv:
        raise SystemExit("--reference-run is set here (reference_view)")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--name")
    name = parser.parse_known_args(argv)[0].name
    if not name:
        raise SystemExit("--name is required")
    reference_view()
    half_width = float(os.environ.get("KULFAN_HALF_WIDTH", ek.HALF_WIDTH))
    family = ek.KulfanFamily(half_width)                         # one object: its counters cover the whole run
    # shortcut: replaces run_real_ego's module global as run_reprise does for start_design; option of run_real_ego if kept
    rr.rre.load_search_space = lambda *_a, **_k: (family, ek.KulfanSpace(), np.zeros(2 * ek.N_LOW))
    before = set(RUNS.glob(f"*_{name}"))
    try:
        return rr.main(argv + ["--reference-run", VIEW_ARG])
    finally:
        new = sorted(set(RUNS.glob(f"*_{name}")) - before)
        if len(new) == 1:
            record = {**ek.description(half_width), "reference_run_meant": str((rr.COSA / rr.REFERENCE).resolve()),
                      "reference_view": str(VIEW), "acceptability": family.stats, "argv": argv}
            best = new[0] / "results" / "best_section.json"
            if best.exists():
                b = json.loads(best.read_text(encoding="utf-8"))
                record["best_weights_equal_E_c"] = bool(np.allclose(
                    ek.decode(b["scores"])[0], b["kulfan_upper"] + b["kulfan_lower"], rtol=0.0, atol=1e-12))
            (new[0] / "kulfan_space.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            print(f"kulfan space record: {new[0] / 'kulfan_space.json'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
