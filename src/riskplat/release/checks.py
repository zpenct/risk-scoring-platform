"""Release gate checks. Each check takes a ``GateContext`` and returns a ``Check``."""

from __future__ import annotations

from riskplat.release.gate import CheckFn

# Checks run by `make validate`, in this order. Later tasks append to this list.
DEFAULT_CHECKS: list[CheckFn] = []
