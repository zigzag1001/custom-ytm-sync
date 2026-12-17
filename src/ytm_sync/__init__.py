"""ytm-sync: a reliable YouTube Music -> self-hosted library synchronizer."""

from __future__ import annotations

__version__ = "0.1.0"

# Never drop .pyc files into the source tree (or an installed location) when the
# application is started.  Read-only runs must not create files anywhere.
import sys as _sys

_sys.dont_write_bytecode = True

__all__ = ["__version__"]
