"""``python -m gigalog <command> ...``: the same as the ``gigalog`` console script (see :mod:`gigalog.cli`)."""

import sys

from .cli import main

sys.exit(main())
