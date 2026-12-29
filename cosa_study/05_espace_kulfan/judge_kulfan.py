"""
Judge of a run of run_kulfan.py: cosa/scripts/judge_run.py unchanged (same map rules, same files judge.txt and
judge_named.json), but the section's scores are Kulfan coordinates z, not PCA scores: carte_verite would decode them
through the PCA of its SEARCH_SPACE (another section of the same dimension, silently). Two replacements in
carte_verite, for this process only:
  - the problem of its code runner decodes with espace_kulfan (w16 = E (c_Intens + z));
  - its TruthMap decodes the record's weights the same way and refuses to compute any section other than the run's
    final one (the standard sections current / best_ref_1cond are PCA scores: their records must come from
    --seed-from, judge_run copies them into a new map folder).
Checked: the record's 16 weights = the 16 weights of the run's best_section.json = E c of the returned section.
Usage (from cosa/ or anywhere): ..\\.venv-mds\\Scripts\\python ..\\cosa_study\\05_espace_kulfan\\judge_kulfan.py
  runs\\<run> --map runs\\<run>\\results\\judge_map --workers 2 --hours 3
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import espace_kulfan as ek  # noqa: E402
for _path in (ek.COSA / "scripts", HERE.parent / "01_ameliorations_cosa"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import carte_verite as cv  # noqa: E402  (the module judge_run imports)
import judge_run  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hours", type=float, default=3.0)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    final_id = f"{run.name}_best"
    best = json.loads((run / "results" / "best_section.json").read_text(encoding="utf-8"))
    weights = np.array(best["kulfan_upper"] + best["kulfan_lower"], dtype=float)
    if not np.allclose(ek.decode(best["scores"])[0], weights, rtol=0.0, atol=1e-12):
        raise SystemExit(f"{run.name}: best_section.json weights are not E c of its scores (not a run_kulfan run?)")
    space, family = ek.KulfanSpace(), ek.KulfanFamily()
    import_cosa = cv.import_cosa

    def kulfan_import(log):
        *modules, real_foil_problem = import_cosa(log)
        return (*modules, lambda _pca, _family: real_foil_problem(space, family))

    class KulfanTruthMap(cv.TruthMap):
        def __init__(self, *a, **kw):
            a = list(a)
            a[7], a[8] = np.zeros(2 * ek.N_LOW), space.decode          # z_current, decode (cv.main's call)
            super().__init__(*a, **kw)

        def new_record(self, s, rank):
            if s["id"] != final_id:
                raise SystemExit(f"{s['id']} would be computed with the Kulfan decoding: only {final_id} may be")
            return super().new_record(s, rank)

    # shortcut: replaces carte_verite internals for this process; give carte_verite a decode option if kept
    cv.import_cosa, cv.TruthMap = kulfan_import, KulfanTruthMap
    judge_run.main([str(run), "--map", str(args.map), "--workers", str(args.workers), "--hours", str(args.hours)])
    rec = pickle.loads((args.map / "sections" / f"{final_id}.pkl").read_bytes())
    if not np.allclose(rec["weights"], weights, rtol=0.0, atol=1e-12):
        raise SystemExit(f"{final_id}: the judged weights are not the run's section")
    print(f"judged weights = E c of the returned section (max gap {np.abs(rec['weights'] - weights).max():.1e})",
          flush=True)


if __name__ == "__main__":
    main()
