#!/usr/bin/env python3
"""Plan, inspect or explicitly run one common-parent KV-RSD comparison."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from improving.kv_rsd_fork import main


if __name__ == "__main__":
    raise SystemExit(main())
