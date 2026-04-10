"""
time_grid — Shared non-overlapping interval partitioner.

Role
----
Defines the :class:`TimeGrid`, the single source of truth for how the
observation window is partitioned into non-overlapping ``(left, right]``
model intervals of width ``dt_model_s`` seconds. Every feature module
(``realised_var``, ``news_var``, ``entropy``, ``expected_value``) receives
the same ``TimeGrid`` instance so the three output series are guaranteed
to share an index.

Convention
----------
All intervals are **half-open on the left, closed on the right**:
``(left, right]``. A timestamp that lands exactly on a boundary belongs
to the interval ending at that boundary. This matches the convention used
by :func:`src.data.stock.compute_log_returns`, which indexes each return
by the **later** of its two bracket timestamps — so a return whose
timestamp equals ``model_edges[k+1]`` belongs to interval ``k``.

Design decisions
----------------
- **D-003** — Strict non-overlap is enforced mechanically by a single
  ``np.searchsorted`` call in :meth:`TimeGrid.assign_to_intervals`.
- **D-014** — Dev-mode default anchor is ``"sliding_now"`` (sliding window
  ending at ``floor(now, dt_model_s)``). Production mode
  (``"announcement"``) resolves the grid from the event's
  ``announcement_time`` via ``cfg["timeline"]["time_0_anchor"]``.
- **D-015** — :meth:`resample_last` takes the last Polymarket tick in each
  interval, then forward-fills empty intervals from the previous *model
  bin* (not from the previous raw tick).

Implemented in: Phase 2
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

AnchorMode = Literal["sliding_now", "announcement"]

_VALID_ANCHORS: frozenset[str] = frozenset({"sliding_now", "announcement"})


class TimeGrid:
    """Non-overlapping ``(left, right]`` interval partition shared across features.

    A :class:`TimeGrid` is immutable after construction. Callers should
    prefer :meth:`from_config` to the raw constructor.

    Attributes:
        start: Left edge of the first model interval (UTC tz-aware).
        end: Right edge of the last model interval (UTC tz-aware).
        dt_model_s: Model-interval width in seconds.
        dt_stock_s: Stock-bar width in seconds.
        ratio: Expected number of stock bars per model interval
            (``dt_model_s // dt_stock_s``).
        n_intervals: Number of model intervals in the grid.
        model_edges: Length ``n_intervals + 1`` UTC ``DatetimeIndex`` of
            model-interval boundaries.
        stock_edges: Length ``n_intervals * ratio + 1`` UTC ``DatetimeIndex``
            of stock-bar boundaries.
        right_edges: Length ``n_intervals`` UTC ``DatetimeIndex`` equal to
            ``model_edges[1:]``. This is the index every feature series uses.
        anchor_mode: ``"sliding_now"`` or ``"announcement"``. Kept for
            introspection only; has no effect on post-construction behaviour.
    """

    def __init__(
        self,
        start: pd.Timestamp,
        dt_model_s: int,
        dt_stock_s: int,
        n_intervals: int,
        anchor_mode: AnchorMode = "sliding_now",
    ) -> None:
        if not isinstance(start, pd.Timestamp):
            raise TypeError(f"start must be a pd.Timestamp, got {type(start).__name__}")
        if start.tzinfo is None:
            raise ValueError("start must be timezone-aware (UTC)")
        if start.tz is not None and str(start.tz) != "UTC":
            start = start.tz_convert("UTC")

        if not isinstance(dt_model_s, int) or dt_model_s <= 0:
            raise ValueError(f"dt_model_s must be a positive int, got {dt_model_s!r}")
        if not isinstance(dt_stock_s, int) or dt_stock_s <= 0:
            raise ValueError(f"dt_stock_s must be a positive int, got {dt_stock_s!r}")
        if dt_model_s % dt_stock_s != 0:
            raise ValueError(
                f"dt_model_s ({dt_model_s}) must be an integer multiple of "
                f"dt_stock_s ({dt_stock_s})"
            )
        if not isinstance(n_intervals, int) or n_intervals <= 0:
            raise ValueError(f"n_intervals must be a positive int, got {n_intervals!r}")
        if anchor_mode not in _VALID_ANCHORS:
            raise ValueError(
                f"anchor_mode must be one of {sorted(_VALID_ANCHORS)}, got {anchor_mode!r}"
            )

        self.start: pd.Timestamp = start
        self.dt_model_s: int = dt_model_s
        self.dt_stock_s: int = dt_stock_s
        self.ratio: int = dt_model_s // dt_stock_s
        self.n_intervals: int = n_intervals
        self.anchor_mode: AnchorMode = anchor_mode

        window = pd.Timedelta(seconds=dt_model_s * n_intervals)
        self.end: pd.Timestamp = start + window

        model_step = pd.Timedelta(seconds=dt_model_s)
        stock_step = pd.Timedelta(seconds=dt_stock_s)
        self.model_edges: pd.DatetimeIndex = pd.date_range(
            start=self.start, end=self.end, freq=model_step, tz="UTC"
        )
        self.stock_edges: pd.DatetimeIndex = pd.date_range(
            start=self.start, end=self.end, freq=stock_step, tz="UTC"
        )
        self.right_edges: pd.DatetimeIndex = self.model_edges[1:]

        # Post-construction invariants.
        if len(self.model_edges) != n_intervals + 1:
            raise ValueError(  # pragma: no cover - sanity
                f"model_edges has length {len(self.model_edges)}, "
                f"expected {n_intervals + 1}"
            )
        if len(self.stock_edges) != n_intervals * self.ratio + 1:
            raise ValueError(  # pragma: no cover - sanity
                f"stock_edges has length {len(self.stock_edges)}, "
                f"expected {n_intervals * self.ratio + 1}"
            )
        # Finer grid must exactly subsume the coarser grid.
        subsampled = self.stock_edges[:: self.ratio]
        if not subsampled.equals(self.model_edges):
            raise ValueError(  # pragma: no cover - sanity
                "stock_edges[::ratio] does not equal model_edges — "
                "grid construction is inconsistent"
            )

    # ── Constructors ─────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        *,
        anchor: AnchorMode = "sliding_now",
        now: pd.Timestamp | None = None,
    ) -> "TimeGrid":
        """Build a :class:`TimeGrid` from the project config.

        Args:
            cfg: Parsed ``config.yaml`` dict. Reads
                ``cfg["timeline"]["dt_stock_s"]``, ``dt_model_s``, and
                ``window_duration_s``. If ``anchor="announcement"``, also
                reads ``cfg["timeline"]["time_0_anchor"]`` and the active
                entry in ``cfg["event_ticker_map"]``.
            anchor: Either ``"sliding_now"`` (dev default, D-014) or
                ``"announcement"`` (production).
            now: Override for ``pd.Timestamp.utcnow()`` used by the
                sliding-now anchor. Tests should always pass this
                explicitly for determinism.

        Returns:
            A fully-constructed :class:`TimeGrid`.

        Raises:
            ValueError: If config keys are missing or inconsistent
                (dt_model_s not divisible by dt_stock_s, window_duration_s
                not divisible by dt_model_s, etc).
            NotImplementedError: If an unsupported ``time_0_anchor`` value
                is requested.
        """
        timeline = cfg.get("timeline")
        if not isinstance(timeline, dict):
            raise ValueError("cfg['timeline'] is missing or not a dict")

        try:
            dt_stock_s = int(timeline["dt_stock_s"])
            dt_model_s = int(timeline["dt_model_s"])
            window_duration_s = int(timeline["window_duration_s"])
        except KeyError as exc:
            raise ValueError(f"cfg['timeline'] missing key: {exc.args[0]}") from exc

        if dt_model_s % dt_stock_s != 0:
            raise ValueError(
                f"dt_model_s ({dt_model_s}) must be an integer multiple of "
                f"dt_stock_s ({dt_stock_s})"
            )
        if window_duration_s % dt_model_s != 0:
            raise ValueError(
                f"window_duration_s ({window_duration_s}) must be an integer "
                f"multiple of dt_model_s ({dt_model_s})"
            )
        n_intervals = window_duration_s // dt_model_s

        if anchor == "sliding_now":
            if now is None:
                now = pd.Timestamp.utcnow()
            if now.tzinfo is None:
                now = now.tz_localize("UTC")
            else:
                now = now.tz_convert("UTC")
            # Floor to the nearest dt_model_s boundary.
            end = now.floor(f"{dt_model_s}s")
            start = end - pd.Timedelta(seconds=window_duration_s)
            logger.debug(
                "TimeGrid sliding_now: now=%s end=%s start=%s n=%d",
                now, end, start, n_intervals,
            )
            return cls(
                start=start,
                dt_model_s=dt_model_s,
                dt_stock_s=dt_stock_s,
                n_intervals=n_intervals,
                anchor_mode="sliding_now",
            )

        if anchor == "announcement":
            time_0_anchor = timeline.get("time_0_anchor", "24h_before_announcement")
            if time_0_anchor != "24h_before_announcement":
                raise NotImplementedError(
                    f"time_0_anchor={time_0_anchor!r} is not implemented; "
                    f"only '24h_before_announcement' is supported in Phase 2"
                )
            event_map = cfg.get("event_ticker_map") or []
            active_cond_id = cfg.get("polymarket", {}).get("market_condition_id")
            matches = [
                e for e in event_map if e.get("market_condition_id") == active_cond_id
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"expected exactly 1 event_ticker_map entry matching "
                    f"polymarket.market_condition_id={active_cond_id!r}, "
                    f"found {len(matches)}"
                )
            ann_str = matches[0].get("announcement_time")
            if not ann_str:
                raise ValueError(
                    "active event_ticker_map entry is missing 'announcement_time'"
                )
            announcement = pd.Timestamp(ann_str)
            if announcement.tzinfo is None:
                announcement = announcement.tz_localize("UTC")
            else:
                announcement = announcement.tz_convert("UTC")
            end = announcement
            start = end - pd.Timedelta(seconds=window_duration_s)
            logger.debug(
                "TimeGrid announcement: ann=%s start=%s n=%d",
                announcement, start, n_intervals,
            )
            return cls(
                start=start,
                dt_model_s=dt_model_s,
                dt_stock_s=dt_stock_s,
                n_intervals=n_intervals,
                anchor_mode="announcement",
            )

        raise ValueError(
            f"anchor must be one of {sorted(_VALID_ANCHORS)}, got {anchor!r}"
        )

    # ── Dunder / introspection ───────────────────────────────────────────

    def __len__(self) -> int:
        return self.n_intervals

    def __repr__(self) -> str:
        return (
            f"TimeGrid(start={self.start.isoformat()}, "
            f"end={self.end.isoformat()}, "
            f"dt_model_s={self.dt_model_s}, dt_stock_s={self.dt_stock_s}, "
            f"n_intervals={self.n_intervals}, anchor={self.anchor_mode})"
        )

    # ── Interval enumeration and lookup ──────────────────────────────────

    def iter_intervals(self) -> Iterator[tuple[int, pd.Timestamp, pd.Timestamp]]:
        """Yield ``(k, left, right)`` for every ``(left, right]`` interval.

        Yields:
            Tuples ``(k, left, right)`` with ``k in range(n_intervals)``,
            ``left = model_edges[k]``, ``right = model_edges[k+1]``.
        """
        for k in range(self.n_intervals):
            yield k, self.model_edges[k], self.model_edges[k + 1]

    def interval_index_for(self, ts: pd.Timestamp) -> int | None:
        """Return the interval index ``k`` containing ``ts``, or ``None``.

        A timestamp equal to ``self.start`` is outside the grid (the first
        interval is open on the left). A timestamp equal to ``self.end``
        belongs to the last interval (right-closed).

        Args:
            ts: UTC tz-aware timestamp.

        Returns:
            Integer ``k`` such that ``model_edges[k] < ts <= model_edges[k+1]``,
            or ``None`` if ``ts`` is outside ``(start, end]``.

        Raises:
            ValueError: If ``ts`` is not tz-aware.
        """
        if ts.tzinfo is None:
            raise ValueError("ts must be timezone-aware")
        if ts.tz is not None and str(ts.tz) != "UTC":
            ts = ts.tz_convert("UTC")
        if ts <= self.start or ts > self.end:
            return None
        # side='left' + subtract 1 implements (left, right]: a ts equal to a
        # boundary maps to the interval ending at that boundary.
        edges_i8 = self.model_edges.asi8
        k = int(np.searchsorted(edges_i8, ts.value, side="left")) - 1
        # Clamp to [0, n_intervals-1] defensively.
        k = max(0, min(k, self.n_intervals - 1))
        return k

    def assign_to_intervals(
        self, timestamps: pd.DatetimeIndex | pd.Series
    ) -> np.ndarray:
        """Vectorised map from timestamps to interval index (``-1`` if out of range).

        A timestamp equal to ``self.start`` maps to ``-1`` (open left edge);
        a timestamp equal to ``self.end`` maps to the last interval (closed
        right edge). All other timestamps outside ``(start, end]`` map to
        ``-1``.

        Args:
            timestamps: A ``DatetimeIndex`` or a ``Series`` of timestamps.
                Must be UTC tz-aware. A ``Series`` is converted to a
                ``DatetimeIndex`` internally.

        Returns:
            An ``int64`` numpy array of the same length as the input.

        Raises:
            ValueError: If the timestamps are not tz-aware or not UTC.
        """
        if isinstance(timestamps, pd.Series):
            # pd.DatetimeIndex(series) preserves the series' tz if it has one.
            idx = pd.DatetimeIndex(timestamps)
        else:
            idx = timestamps

        if idx.tz is None:
            raise ValueError("timestamps must be timezone-aware (UTC)")
        if str(idx.tz) != "UTC":
            idx = idx.tz_convert("UTC")

        ts_i8 = idx.asi8
        edges_i8 = self.model_edges.asi8
        # side='left' + subtract 1 gives the interval index under (left, right].
        ks = np.searchsorted(edges_i8, ts_i8, side="left").astype(np.int64) - 1
        # Mark out-of-range as -1. A ts == self.start gives k=-1 naturally
        # (before the first interval). A ts > self.end gives k >= n_intervals.
        # A ts < self.start gives k < 0 as well.
        out_of_range = (ts_i8 <= edges_i8[0]) | (ts_i8 > edges_i8[-1])
        ks[out_of_range] = -1
        # Clamp lingering overflow (shouldn't happen but defensive).
        ks[(ks >= self.n_intervals)] = -1
        return ks

    # ── Polymarket resampling (D-015) ────────────────────────────────────

    def resample_last(
        self,
        wide_df: pd.DataFrame,
        value_cols: Sequence[str] = ("p_yes", "p_no"),
        *,
        ts_col: str = "timestamp",
    ) -> pd.DataFrame:
        """Per-interval last-observation resample with inter-interval ffill.

        Implements D-015. For each model interval ``k``, the resampled value
        is the **last** ``value_cols`` row whose timestamp falls strictly
        inside ``(model_edges[k], model_edges[k+1]]``. Empty intervals are
        filled by forward-filling from the previous *model bin's* resampled
        value (not from the most recent raw tick). Leading intervals with
        no data remain ``NaN``.

        Args:
            wide_df: A Polymarket-shaped DataFrame with a ``timestamp``
                column and the requested ``value_cols``. Must be UTC
                tz-aware. Input is not mutated.
            value_cols: Columns to resample.
            ts_col: Name of the timestamp column.

        Returns:
            A DataFrame indexed by :attr:`right_edges` (index name
            ``"timestamp"``) with one column per ``value_cols`` entry.

        Raises:
            ValueError: If required columns are missing or the timestamp
                column is not tz-aware.
        """
        if ts_col not in wide_df.columns:
            raise ValueError(
                f"wide_df is missing timestamp column {ts_col!r}; "
                f"got columns {list(wide_df.columns)}"
            )
        missing = [c for c in value_cols if c not in wide_df.columns]
        if missing:
            raise ValueError(f"wide_df is missing value columns: {missing}")
        if wide_df[ts_col].dt.tz is None:
            raise ValueError(f"wide_df[{ts_col!r}] must be UTC tz-aware")

        # Assign every raw tick to its (left, right] bin.
        ks = self.assign_to_intervals(wide_df[ts_col])
        inside = ks >= 0
        if not np.any(inside):
            # Every row is out of range — return an all-NaN frame on the grid.
            empty = pd.DataFrame(
                {col: np.full(self.n_intervals, np.nan) for col in value_cols},
                index=self.right_edges,
            )
            empty.index.name = "timestamp"
            return empty

        working = wide_df.loc[inside, list(value_cols)].copy()
        working["_k"] = ks[inside]
        # ``.last()`` on a groupby preserves the order of the original rows,
        # and ``wide_df`` is monotonic in time by construction in Phase 1.
        per_bin = working.groupby("_k", sort=True)[list(value_cols)].last()

        # Reindex onto the full [0, n_intervals) range so empty bins surface
        # as NaN before the inter-bin ffill.
        per_bin = per_bin.reindex(range(self.n_intervals))
        filled = per_bin.ffill()

        filled.index = self.right_edges
        filled.index.name = "timestamp"
        return filled

    # ── Stock-return assignment for realised variance ────────────────────

    def align_returns(self, log_returns: pd.Series) -> dict[int, np.ndarray]:
        """Group log returns by the ``(left, right]`` interval they fall into.

        This is the single place where stock returns are assigned to model
        intervals. Each return ends up in **exactly one** bucket (or is
        silently discarded if its timestamp is outside ``(start, end]``).
        This mechanically enforces the non-overlap invariant (D-003).

        Args:
            log_returns: A pandas ``Series`` named ``"log_return"`` with a
                UTC tz-aware ``DatetimeIndex``.

        Returns:
            A ``dict`` mapping each interval index ``k`` in
            ``range(n_intervals)`` to the numpy array of log-return values
            that fall inside it. Intervals with no returns map to an empty
            ``float64`` array (not missing).

        Raises:
            ValueError: If the index is not tz-aware.
        """
        if log_returns.index.tz is None:
            raise ValueError("log_returns index must be UTC tz-aware")

        ks = self.assign_to_intervals(log_returns.index)
        values = log_returns.to_numpy(dtype=float)

        buckets: dict[int, np.ndarray] = {
            k: np.empty(0, dtype=float) for k in range(self.n_intervals)
        }
        inside = ks >= 0
        if not np.any(inside):
            return buckets

        ks_in = ks[inside]
        vals_in = values[inside]
        # Sort by bucket to let np.split do the grouping in one pass.
        order = np.argsort(ks_in, kind="stable")
        ks_sorted = ks_in[order]
        vals_sorted = vals_in[order]
        # Split points between bucket runs.
        change_points = np.where(np.diff(ks_sorted) != 0)[0] + 1
        group_arrays = np.split(vals_sorted, change_points)
        group_keys = np.concatenate(([ks_sorted[0]], ks_sorted[change_points]))
        for k, arr in zip(group_keys, group_arrays):
            buckets[int(k)] = arr
        return buckets
