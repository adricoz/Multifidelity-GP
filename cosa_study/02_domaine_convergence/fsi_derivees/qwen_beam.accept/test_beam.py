"""Hidden acceptance: the project check checks/check_beam.py (independent reference = bdStructure's LinearSystem3D
and central finite differences of bdStructure's assembly), run on the delivered fsiad/beam.py of QWEN_AGENT_WORKDIR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(r"C:/Users/SIM/Desktop/Code-Adri/Multifidelity-GP-Clean/cosa_study/02_domaine_convergence/fsi_derivees/checks")))
from check_beam import *  # noqa: E402,F401,F403
