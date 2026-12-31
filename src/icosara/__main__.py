"""Allow running Icosara directly via ``python -m icosara``."""

from __future__ import annotations

import sys

from icosara.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
