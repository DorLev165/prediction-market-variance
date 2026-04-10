"""
polymarket — Polymarket CLOB API client and data normalisation.

Role
----
Fetches historical probability series for a binary Polymarket market via the
public CLOB API (``clob.polymarket.com``) and the supplementary Gamma API
(``gamma-api.polymarket.com``). No authentication is required for read-only
access (see DECISIONS.md D-008).

The active event is a binary Yes/No market configured in ``config.yaml``
(currently NFLX Q1 2026 GAAP EPS > $0.76, ending 2026-04-16T21:00Z).
Two outcome tokens are polled independently via ``GET /prices-history``;
the two series are outer-joined on timestamp and resampled to a uniform grid.

Returned DataFrame schema (D-009, wide format):

    columns: [timestamp (UTC tz-aware), p_yes (float), p_no (float)]

Bin construction for NewsVar is NOT the responsibility of this module; it
lives in ``src/features/news_var.py``. For binary markets the downstream
variance method is Bernoulli ``p·(1-p)`` (D-010).

Implemented in: Phase 1
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

# Valid interval values accepted by the /prices-history endpoint.
# Discovered empirically against the live CLOB:
#   "1h", "6h", "1d"  — return without an explicit fidelity (sub-minute spacing)
#   "1w"              — REQUIRES explicit fidelity (server enforces minimum 5)
#   "1m"              — 1 MONTH (not 1 minute!); REQUIRES fidelity >= 10
#   "max"             — full history; no fidelity needed
# Note: Polymarket's "1m" interval is one *month*. There is no 1-minute interval.
_VALID_INTERVALS = frozenset({"1h", "6h", "1d", "1w", "1m", "max"})

# Intervals for which the CLOB requires an explicit ``fidelity`` query param.
_FIDELITY_REQUIRED_INTERVALS = frozenset({"1w", "1m"})

# Tolerance on p_yes + p_no ≈ 1 before a WARNING is logged.
_PROBABILITY_SUM_TOLERANCE = 0.05


def fetch_probability_history(
    config: dict,
    start_ts: int | None = None,
    end_ts: int | None = None,
    interval: str | None = "1w",
    fidelity: int | None = 60,
) -> pd.DataFrame:
    """Fetch historical Yes/No probabilities for the configured binary market.

    Polls the CLOB ``/prices-history`` endpoint once per outcome token, then
    outer-joins the two series on timestamp. Validates that probabilities are
    within ``[0, 1]`` and that ``p_yes + p_no`` is close to 1 (log only).

    Args:
        config: Parsed ``config.yaml`` dict. Must contain ``polymarket.base_url``,
            ``polymarket.token_id_yes``, ``polymarket.token_id_no``, and the
            network knobs ``polymarket.max_retries``, ``polymarket.retry_backoff_s``,
            ``polymarket.request_timeout_s``.
        start_ts: Optional Unix epoch seconds for the lower time bound. If both
            ``start_ts`` and ``end_ts`` are supplied, ``interval`` is ignored and
            the request uses ``startTs``/``endTs``/``fidelity``.
        end_ts: Optional Unix epoch seconds for the upper time bound.
        interval: One of ``{"1h", "6h", "1d", "1w", "1m", "max"}``. Used only
            when ``start_ts``/``end_ts`` are not both provided. Defaults to
            ``"1w"``. Note that ``"1m"`` means *one month*, not one minute —
            Polymarket has no 1-minute interval.
        fidelity: Bar spacing in minutes. Required by the CLOB for the
            ``"1w"`` (≥ 5) and ``"1m"`` (≥ 10) intervals; passed through for
            others if non-None. When using ``start_ts``/``end_ts`` directly,
            this is forwarded as ``fidelity``. Defaults to ``60`` (one
            observation per hour) — the value used by the dev-mode 7-day
            / 1-hour grid (DECISIONS.md D-013).

    Returns:
        A ``pd.DataFrame`` with columns ``[timestamp, p_yes, p_no]``, sorted
        ascending by timestamp. Timestamps are tz-aware UTC ``pd.Timestamp``
        values. NaN values from the outer join are forward-filled within each
        token series.

    Raises:
        ValueError: If ``interval`` is not in the supported set, if required
            config keys are missing, if the API response does not match the
            expected schema, or if any probability falls outside ``[0, 1]``.
        httpx.HTTPStatusError: If the Polymarket API returns a 4xx response
            (no retries are attempted on client errors).
    """
    pm_cfg = config.get("polymarket")
    if not isinstance(pm_cfg, dict):
        raise ValueError("config.polymarket section is missing or not a dict")

    base_url: str = pm_cfg["base_url"]
    token_id_yes: str = str(pm_cfg["token_id_yes"])
    token_id_no: str = str(pm_cfg["token_id_no"])
    max_retries: int = int(pm_cfg.get("max_retries", 3))
    backoff_s: float = float(pm_cfg.get("retry_backoff_s", 2.0))
    timeout_s: float = float(pm_cfg.get("request_timeout_s", 10.0))

    use_window = start_ts is not None and end_ts is not None
    if not use_window:
        if interval is None or interval not in _VALID_INTERVALS:
            raise ValueError(
                f"interval must be one of {sorted(_VALID_INTERVALS)}, got {interval!r}"
            )
        if interval in _FIDELITY_REQUIRED_INTERVALS and fidelity is None:
            raise ValueError(
                f"interval={interval!r} requires an explicit fidelity (minutes per bar)"
            )

    with httpx.Client(base_url=base_url, timeout=timeout_s) as client:
        yes_history = _fetch_single_token_history(
            client, token_id_yes, start_ts, end_ts, interval, fidelity,
            max_retries, backoff_s,
        )
        no_history = _fetch_single_token_history(
            client, token_id_no, start_ts, end_ts, interval, fidelity,
            max_retries, backoff_s,
        )

    yes_df = _history_to_frame(yes_history, col_name="p_yes")
    no_df = _history_to_frame(no_history, col_name="p_no")

    _validate_probability_range(yes_df["p_yes"], "p_yes")
    _validate_probability_range(no_df["p_no"], "p_no")

    merged = _merge_and_fill(yes_df, no_df)

    _check_probability_sum(merged)

    logger.info(
        "Fetched Polymarket history: %d rows | range %s → %s",
        len(merged),
        merged["timestamp"].min() if len(merged) else "n/a",
        merged["timestamp"].max() if len(merged) else "n/a",
    )
    return merged


def fetch_market_metadata(config: dict) -> dict[str, Any]:
    """Fetch Gamma-API market metadata for the configured condition ID.

    Args:
        config: Parsed ``config.yaml`` dict. Must contain
            ``polymarket.gamma_url`` and ``polymarket.market_condition_id``.

    Returns:
        A dict with at minimum the keys ``clobTokenIds``, ``outcomes``,
        ``outcomePrices``, ``endDate``, ``question``, and ``slug``. Extra
        keys present in the API response are preserved.

    Raises:
        ValueError: If required config keys are missing or the response is
            not a non-empty JSON array of market objects.
        httpx.HTTPStatusError: On any 4xx response.
    """
    pm_cfg = config.get("polymarket")
    if not isinstance(pm_cfg, dict):
        raise ValueError("config.polymarket section is missing or not a dict")

    gamma_url: str = pm_cfg["gamma_url"]
    condition_id: str = pm_cfg["market_condition_id"]
    timeout_s: float = float(pm_cfg.get("request_timeout_s", 10.0))

    with httpx.Client(base_url=gamma_url, timeout=timeout_s) as client:
        response = client.get("/markets", params={"condition_ids": condition_id})
        response.raise_for_status()
        payload = response.json()

    if not isinstance(payload, list) or not payload:
        raise ValueError(
            f"Expected non-empty JSON array from Gamma API, got {type(payload).__name__}"
        )

    market = payload[0]
    required = {"clobTokenIds", "outcomes", "endDate", "question", "slug"}
    missing = required - set(market.keys())
    if missing:
        raise ValueError(f"Gamma API response missing required fields: {sorted(missing)}")

    logger.info(
        "Fetched Gamma metadata for condition_id=%s: %s",
        condition_id[:16] + "…",
        market.get("question"),
    )
    return market


# ── internal helpers ─────────────────────────────────────────────────────────


def _fetch_single_token_history(
    client: httpx.Client,
    token_id: str,
    start_ts: int | None,
    end_ts: int | None,
    interval: str | None,
    fidelity: int | None,
    max_retries: int,
    backoff_s: float,
) -> list[dict[str, Any]]:
    """GET /prices-history for a single CLOB token id, with retry on 5xx."""
    params: dict[str, Any] = {"market": token_id}
    if start_ts is not None and end_ts is not None:
        params["startTs"] = int(start_ts)
        params["endTs"] = int(end_ts)
        params["fidelity"] = int(fidelity) if fidelity is not None else 1
    else:
        params["interval"] = interval
        if fidelity is not None:
            params["fidelity"] = int(fidelity)

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.get("/prices-history", params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            logger.warning(
                "Polymarket transport error on attempt %d/%d: %s",
                attempt + 1, max_retries + 1, exc,
            )
        else:
            if response.status_code >= 500:
                last_exc = httpx.HTTPStatusError(
                    f"server error {response.status_code}",
                    request=response.request,
                    response=response,
                )
                logger.warning(
                    "Polymarket 5xx on attempt %d/%d (token=%s): %d",
                    attempt + 1, max_retries + 1, token_id[:12] + "…",
                    response.status_code,
                )
            elif response.status_code >= 400:
                # 4xx → fail fast, no retry.
                response.raise_for_status()
            else:
                payload = response.json()
                if not isinstance(payload, dict) or "history" not in payload:
                    raise ValueError(
                        "Polymarket response missing 'history' key: "
                        f"{type(payload).__name__}"
                    )
                history = payload["history"]
                if not isinstance(history, list):
                    raise ValueError(
                        f"Polymarket 'history' must be a list, got {type(history).__name__}"
                    )
                return history

        # Exponential backoff before next attempt (if any).
        if attempt < max_retries:
            sleep_s = backoff_s * (2 ** attempt)
            time.sleep(sleep_s)

    assert last_exc is not None  # for type checker
    raise last_exc


def _history_to_frame(history: list[dict[str, Any]], col_name: str) -> pd.DataFrame:
    """Normalise a raw ``history`` list into a 2-column DataFrame."""
    if not history:
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                             col_name: pd.Series(dtype="float64")})

    rows: list[dict[str, Any]] = []
    for point in history:
        if not isinstance(point, dict) or "t" not in point or "p" not in point:
            raise ValueError(f"Malformed history point (missing t/p): {point!r}")
        try:
            t_int = int(point["t"])
            p_val = float(point["p"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric history point: {point!r}") from exc
        rows.append({"timestamp": pd.Timestamp(t_int, unit="s", tz="UTC"),
                     col_name: p_val})

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def _validate_probability_range(series: pd.Series, label: str) -> None:
    """Raise ValueError if any value is outside [0, 1] (NaN allowed)."""
    values = series.dropna()
    if values.empty:
        return
    lo = float(values.min())
    hi = float(values.max())
    if lo < 0.0 or hi > 1.0:
        raise ValueError(
            f"{label} out of range [0,1]: min={lo:.4f}, max={hi:.4f}"
        )


def _merge_and_fill(
    yes_df: pd.DataFrame, no_df: pd.DataFrame
) -> pd.DataFrame:
    """Outer-join Yes/No frames on timestamp; forward-fill within each series."""
    if yes_df.empty and no_df.empty:
        return pd.DataFrame({
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "p_yes": pd.Series(dtype="float64"),
            "p_no": pd.Series(dtype="float64"),
        })

    merged = pd.merge(yes_df, no_df, on="timestamp", how="outer")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    missing_yes_before = int(merged["p_yes"].isna().sum())
    missing_no_before = int(merged["p_no"].isna().sum())
    if missing_yes_before or missing_no_before:
        logger.warning(
            "Forward-filling Polymarket gaps: p_yes=%d, p_no=%d rows",
            missing_yes_before, missing_no_before,
        )

    merged["p_yes"] = merged["p_yes"].ffill()
    merged["p_no"] = merged["p_no"].ffill()

    # Drop any leading rows where ffill could not fill (no prior observation).
    merged = merged.dropna(subset=["p_yes", "p_no"]).reset_index(drop=True)
    return merged


def _check_probability_sum(df: pd.DataFrame) -> None:
    """Log a warning if median |p_yes + p_no - 1| exceeds tolerance."""
    if df.empty:
        return
    total = df["p_yes"] + df["p_no"]
    drift = float((total - 1.0).abs().median())
    if drift > _PROBABILITY_SUM_TOLERANCE:
        logger.warning(
            "Median |p_yes+p_no-1| = %.4f exceeds tolerance %.2f "
            "(possible stale snapshot or partial order-book fill)",
            drift, _PROBABILITY_SUM_TOLERANCE,
        )
