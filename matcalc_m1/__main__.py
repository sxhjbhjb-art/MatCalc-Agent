"""Module entry point for `python -m matcalc_m1`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
