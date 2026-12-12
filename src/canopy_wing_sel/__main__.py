"""Module execution entrypoint for `python3 -m canopy_wing_sel`."""

from __future__ import annotations

import sys

from canopy_wing_sel.cli import main

if __name__ == "__main__":
    sys.exit(main())
