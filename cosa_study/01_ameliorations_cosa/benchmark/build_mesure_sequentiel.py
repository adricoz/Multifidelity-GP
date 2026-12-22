"""
Builds mesure_sequentiel.ipynb (arm v2_seq, seq.py) from whatever records exist in seq_k5/v2_seq, then executes it.
Anyone can rerun it: python build_mesure_sequentiel.py   (from this folder, .venv-mds or the conda interpreter)
The promise cell is fixed text written before any full run; the conclusion cell is computed from the records.
"""
import pickle
import subprocess
import sys
from pathlib import Path

import nbformat as nbf
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import problems as pb  # noqa: E402

PROMISE = """## Promesses écrites le 2026-12-22 vers 15 h, avant tout run complet
Bras `v2_seq` : la boucle v2 avec une seule section par itération, le maximiseur de l'EI far sur tout le domaine
admissible (ensemble Sobol fixe + Nelder-Mead, identique pour toutes les graines) ; tout le reste est celui de v2.
k5, 10 graines, budget B = 4000 s de temps de code modélisé, même lecture que le banc.

- **(P1)** `v2_seq` finit dans le bassin global pour au moins 8 graines sur 10 au temps de code B (v2 : 3 ; EGO sur la
  vitesse : 8 sur 8).
- **(P2)** il prend au moins 5 fois plus de décisions séquentielles que v2 dans le même budget de code.

Verdicts tels que mesurés ; si P1 échoue, dire où la chaîne casse, chiffres à l'appui."""


def summary():
    """Numbers for the conclusion cell (same reading as the notebook cells)."""
    rows = []
    for s in range(10):
        p = HERE / "seq_k5" / "v2_seq" / f"seed{s}.pkl"
        if not p.exists():
            continue
        d = pickle.loads(p.read_bytes())
        v2 = pickle.loads((HERE / "results" / "v2" / "k5" / f"seed{s}.pkl").read_bytes())
        prob = pb.make_problem("k5", s)
        fin = "record" in d
        z = d["record"]["final"]["z"] if fin else d["log"][-1]["incumbent_after"]
        rows.append({"seed": s, "finished": fin, "wall_stop": bool(d.get("stopped_by_wall", False)),
                     "glob": bool(prob.in_global_basin(z)), "decisions": len(d["log"]), "v2_decisions": v2["n_updates"]})
    return rows


def conclusion(rows):
    if not rows:
        return "# Mesure : la boucle menée comme un EGO (une section par itération)\n**Pas encore de résultat.**"
    fin = [r for r in rows if r["finished"] and not r["wall_stop"]]
    p1 = sum(r["glob"] for r in fin)
    ratio = [r["decisions"] / r["v2_decisions"] for r in fin]
    return (f"# Mesure : la boucle menée comme un EGO (une section par itération)\n\n"
            f"**État :** {len(fin)} graines finies au budget B, {sum(r['wall_stop'] for r in rows)} arrêtées par le "
            f"plafond de temps, {sum(not r['finished'] for r in rows)} en cours.\n"
            f"1. **P1** : {p1}/{len(fin)} graines finies dans le bassin global → "
            f"{'tenue' if len(fin) == 10 and p1 >= 8 else ('non tenue' if len(fin) - p1 > 2 else 'pas encore décidée')}.\n"
            f"2. **P2** : décisions / décisions de v2 = {min(ratio, default=np.nan):.1f} à {max(ratio, default=np.nan):.1f} → "
            f"{'tenue' if fin and min(ratio) >= 5 else ('non tenue' if fin else 'pas encore décidée')}.\n"
            f"3. Où la chaîne casse : voir la dernière table (sections choisies dans le bassin global, plus rapides que "
            f"l'incumbent, niveau 2, devenues incumbent).")


CELLS = [
    r"""
import pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import plotly.graph_objects as go
sys.path.insert(0, '.')
import problems as pb
warnings.filterwarnings('ignore')
load = lambda p: pickle.loads(Path(p).read_bytes())
rows, traces = [], {}
for s in range(10):
    p = Path(f'seq_k5/v2_seq/seed{s}.pkl')
    if not p.exists():
        continue
    d, prob = load(p), pb.make_problem('k5', s)
    v2, ego = load(f'results/v2/k5/seed{s}.pkl'), Path(f'results/ego/k5/seed{s}.pkl')
    fin = 'record' in d
    z = d['record']['final']['z'] if fin else d['log'][-1]['incumbent_after']
    state = ('arrêté par le plafond' if d.get('stopped_by_wall') else 'fini au budget B') if fin else 'en cours'
    rows.append({'seed': s, 'état': state, 'décisions v2_seq': len(d['log']), 'décisions v2': v2['n_updates'],
                 'décisions EGO': load(ego)['n_updates'] if ego.exists() else np.nan,
                 'temps de code atteint (s)': d['log'][-1]['code_s'], 'heures murales': d['log'][-1]['wall_s'] / 3600,
                 'bassin global (fin)': prob.in_global_basin(z), 'v2 : bassin global': prob.in_global_basin(v2['final']['z']),
                 'perte (kt)': prob.loss(z)})
    traces[s] = [(e['code_s'], prob.true_speed(e['incumbent_after'])[0] - prob.true_optimum()[1]) for e in d['log']]
t = pd.DataFrame(rows).set_index('seed'); display(t.round(3))
fin = t[t['état'] == 'fini au budget B']
print(f"P1: {int(fin['bassin global (fin)'].sum())}/{len(fin)} finished seeds in the global basin (need >= 8/10)")
print('P2: decisions ratio v2_seq / v2 on finished seeds:', (fin['décisions v2_seq'] / fin['décisions v2']).round(1).to_dict())
assert len(t) > 0
""",
    r"""
fig = go.Figure()
for s, tr in traces.items():
    a = np.array(tr)
    fig.add_scatter(x=a[:, 0], y=a[:, 1], mode='lines', name=f'graine {s}')
fig.add_vline(x=4000, line_dash='dot')
fig.update_layout(title="Vitesse vraie de l'incumbent moins l'optimum vrai, au fil du temps de code (v2_seq, k5)",
                  xaxis_title='temps de code modélisé (s)', yaxis_title='kt (0 = optimum vrai)', height=380)
fig.show()
""",
    r"""
chain = []
for s in range(10):
    p = Path(f'seq_k5/v2_seq/seed{s}.pkl')
    if not p.exists():
        continue
    d, prob = load(p), pb.make_problem('k5', s)
    zs, w = prob.true_optimum()[0], prob.widths[0]
    refs = [e for e in d['log'] if e['ref']]
    g = [prob.in_global_basin(e['ref']['z']) for e in refs]
    faster = [prob.true_speed(e['ref']['z'])[0] > prob.true_speed(e['ref']['incumbent'])[0] for e in refs]
    first = next((e['iteration'] for e in d['log'] if prob.in_global_basin(e['incumbent_after'])), None)
    chain.append({'seed': s, 'décisions': len(refs), 'choisies dans le bassin global (%)': 100 * np.mean(g),
                  'choisies plus rapides que incumbent (%)': 100 * np.mean(faster),
                  'évaluées au niveau 2': sum(1 for e in refs if 2 in e['far_selected_levels']),
                  'devenues incumbent': sum(bool(np.allclose(e['ref']['z'], e['incumbent_after'])) for e in refs),
                  'dist min à z* / w': min(np.linalg.norm(e['ref']['z'] - zs) for e in refs) / w,
                  'itération d\'entrée dans le bassin global': first})
display(pd.DataFrame(chain).set_index('seed').round(2))
""",
]

TEXT = [
    """## Ce qui est mesuré
Une décision = une itération = une section choisie, évaluée par point fixe, puis comparée à l'incumbent. La dimension
de l'espace des sections est 5. Le temps de code est le temps modélisé des codes (niveau 1 : 0,4 s par run ; niveau 2 :
8 s par run + 220 s de polaire par nouvelle section). Un run « arrêté par le plafond » a dépassé le temps mural maximal
fixé avant le lancement, avant d'avoir épuisé B : sa ligne n'entre pas dans les verdicts.""",
    """## Où la chaîne casse
Pour chaque graine, les sections choisies : dans le bassin global ou non, vraiment plus rapides que l'incumbent ou non,
évaluées au niveau 2 ou non, devenues incumbent ou non, leur distance minimale à l'optimum vrai $z^*$ (en largeurs de
bassin), et l'itération où l'incumbent entre dans le bassin global.""",
]


def main():
    rows = summary()
    nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "venv-mds", "display_name": "venv-mds",
                                                      "language": "python"}})
    nb.cells = [nbf.v4.new_markdown_cell(conclusion(rows)), nbf.v4.new_markdown_cell(PROMISE),
                nbf.v4.new_markdown_cell(TEXT[0]), nbf.v4.new_code_cell(CELLS[0].strip()),
                nbf.v4.new_code_cell(CELLS[1].strip()), nbf.v4.new_markdown_cell(TEXT[1]),
                nbf.v4.new_code_cell(CELLS[2].strip())]
    out = HERE / "mesure_sequentiel.ipynb"
    nbf.write(nb, out)
    if rows:
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.kernel_name=venv-mds", "--ExecutePreprocessor.timeout=1200", str(out)],
                       cwd=HERE, check=True)
    print(f"{len(nb.cells)} cells -> {out} ({len(rows)} seeds with a record)")


if __name__ == "__main__":
    main()
