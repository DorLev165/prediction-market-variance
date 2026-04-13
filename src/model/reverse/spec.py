"""
spec — Reverse ARDL specification container.

The reverse model has four regressor groups — the same count as the
forward model, but with different economic content:

========== ============ =============== ============ ====================
Group      Column name  Lag range       Start lag    Rationale
========== ============ =============== ============ ====================
AR         delta_lhs    L1..p           1 (no L0)    Persistence in ΔEV
RV         realized_var L0..q           0            Volatility = info
Signed ret log_return   L0..r           0            Directional signal
Abs ret    abs_return   L0..s           0            Unsigned intensity
========== ============ =============== ============ ====================
"""

from __future__ import annotations

from dataclasses import dataclass


REVERSE_REGRESSOR_GROUPS: tuple[str, ...] = (
    "delta_lhs",
    "realized_var",
    "log_return",
    "abs_return",
)


@dataclass(frozen=True)
class ReverseARDLSpec:
    """Immutable lag specification for the reverse ARDL model.

    Attributes:
        p: Number of autoregressive lags of the LHS variable (``1..p``).
            ``p = 0`` means no AR term. Unlike the distributed-lag groups,
            the AR term starts at lag 1 (the current value cannot predict
            itself).
        q: Number of distributed lags of ``realized_var`` (``0..q``).
        r: Number of distributed lags of ``log_return`` (``0..r``).
        s: Number of distributed lags of ``abs_return`` (``0..s``).
    """

    p: int
    q: int
    r: int
    s: int

    def __post_init__(self) -> None:
        for name in ("p", "q", "r", "s"):
            val = getattr(self, name)
            if not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative int, got {val!r}")

    @property
    def max_lag(self) -> int:
        """Largest lag appearing anywhere in the spec (drives warm-up drop)."""
        return max(self.p, self.q, self.r, self.s)

    @property
    def n_coefficients(self) -> int:
        """Number of columns in the design matrix including the intercept.

        Layout: const + p AR lags + (q+1) RV lags + (r+1) signed-return
        lags + (s+1) abs-return lags.
        """
        return 1 + self.p + (self.q + 1) + (self.r + 1) + (self.s + 1)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.p, self.q, self.r, self.s)
