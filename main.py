"""Pintu masuk utama.

    python main.py              # download -> inspect -> run -> figures
    python main.py download     # atau: inspect | run | figures
"""

import sys
from pathlib import Path

# supaya jalan juga tanpa `pip install -e .` / `uv sync`
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mipso_uctp.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
