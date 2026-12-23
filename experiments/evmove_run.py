"""Starts `evmove.py` so that its worker processes load no PyTorch.

    python experiments/evmove_run.py train --data <dir> --out <dir> ...   (evmove.py's arguments)

A worker process runs the starting script again as its own main (Python's `spawn`). Started
from `evmove.py`, each worker therefore loads PyTorch and the graphics card's libraries,
0.9 GB of the PC's memory a process, to make rows with NumPy alone. Started from here, a
worker runs these few lines and then loads only the rows' module (`evmove_rows.py`).
"""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evmove

    evmove.main()
