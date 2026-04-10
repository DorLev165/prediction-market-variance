"""Unit and live tests for ``src.data.polymarket``.

The unit tests in this module are hermetic: they patch ``httpx.Client`` so no
real network traffic is generated. A small live smoke test at the bottom is
marked ``@pytest.mark.network`` and is skipped by default (see ``pytest.ini``).
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
import pytest

from src.data.polymarket import (
    fetch_market_metadata,
    fetch_probability_history,
)


# ── helpers ──────────────────────────────────────────────────────────────────


def _mock_response(status_code: int, json_payload: object) -> MagicMock:
    """Build a mock httpx.Response-like object with the given status + body."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_payload
    resp.request = MagicMock()
    if status_code >= 400:
        def _raise() -> None:
            raise httpx.HTTPStatusError(
                f"client error {status_code}",
                request=resp.request,
                response=resp,
            )
        resp.raise_for_status.side_effect = _raise
    else:
        resp.raise_for_status.return_value = None
    return resp


def _patch_client_with_responses(responses: list[MagicMock]):
    """Return a patch context manager for ``httpx.Client`` whose ``.get`` returns
    the given responses in order across all instances."""
    response_iter = iter(responses)

    mock_client_instance = MagicMock()
    mock_client_instance.get.side_effect = lambda *a, **kw: next(response_iter)
    mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
    mock_client_instance.__exit__ = MagicMock(return_value=False)

    return patch("src.data.polymarket.httpx.Client", return_value=mock_client_instance), mock_client_instance


# ── unit tests ───────────────────────────────────────────────────────────────


def test_fetch_probability_history_happy_path(
    minimal_config,
    sample_polymarket_history_yes,
    sample_polymarket_history_no,
):
    """Both tokens return overlapping series → wide-format DataFrame."""
    yes_resp = _mock_response(200, sample_polymarket_history_yes)
    no_resp = _mock_response(200, sample_polymarket_history_no)
    patcher, client = _patch_client_with_responses([yes_resp, no_resp])

    with patcher:
        df = fetch_probability_history(minimal_config, interval="1h")

    assert list(df.columns) == ["timestamp", "p_yes", "p_no"]
    assert len(df) == 5  # outer join produces 5 unique timestamps
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].dt.tz is not None
    # First row: both tokens present.
    assert df.iloc[0]["p_yes"] == pytest.approx(0.70)
    assert df.iloc[0]["p_no"] == pytest.approx(0.30)
    # Last row: both present.
    assert df.iloc[-1]["p_yes"] == pytest.approx(0.75)
    assert df.iloc[-1]["p_no"] == pytest.approx(0.25)
    # Two GET calls, one per token.
    assert client.get.call_count == 2


def test_fetch_probability_history_forward_fills(
    minimal_config,
    sample_polymarket_history_yes,
    sample_polymarket_history_no,
    caplog,
):
    """The NO series has a gap; outer-join + ffill must produce a non-NaN p_no
    at the YES-only timestamp, and a WARNING must be emitted."""
    yes_resp = _mock_response(200, sample_polymarket_history_yes)
    no_resp = _mock_response(200, sample_polymarket_history_no)
    patcher, _ = _patch_client_with_responses([yes_resp, no_resp])

    with patcher, caplog.at_level(logging.WARNING, logger="src.data.polymarket"):
        df = fetch_probability_history(minimal_config, interval="1h")

    assert df["p_yes"].isna().sum() == 0
    assert df["p_no"].isna().sum() == 0
    # The YES-only timestamp (1_775_807_200) must have inherited p_no=0.28
    # from the previous NO observation via ffill.
    gap_row = df[df["timestamp"] == pd.Timestamp(1_775_807_200, unit="s", tz="UTC")]
    assert len(gap_row) == 1
    assert gap_row.iloc[0]["p_no"] == pytest.approx(0.28)
    # WARNING should mention forward-fill.
    assert any("Forward-filling" in rec.message for rec in caplog.records)


def test_fetch_probability_history_raises_on_4xx(minimal_config):
    """A 400 from the first token call must propagate as HTTPStatusError."""
    bad = _mock_response(400, {"error": "bad request"})
    patcher, _ = _patch_client_with_responses([bad])

    with patcher, pytest.raises(httpx.HTTPStatusError):
        fetch_probability_history(minimal_config, interval="1h")


def test_fetch_probability_history_retries_on_5xx(
    minimal_config,
    sample_polymarket_history_yes,
    sample_polymarket_history_no,
):
    """5xx errors must trigger retry up to ``max_retries`` then succeed."""
    # max_retries=2 in fixture → 3 attempts total per token. We make the first
    # YES attempt 503, then succeed; NO succeeds first try.
    yes_503 = _mock_response(503, {})
    yes_ok = _mock_response(200, sample_polymarket_history_yes)
    no_ok = _mock_response(200, sample_polymarket_history_no)
    patcher, client = _patch_client_with_responses([yes_503, yes_ok, no_ok])

    with patcher:
        df = fetch_probability_history(minimal_config, interval="1h")

    # 1 retry on YES + success + 1 NO call = 3 GETs.
    assert client.get.call_count == 3
    assert len(df) == 5


def test_fetch_probability_history_rejects_bad_probability(minimal_config):
    """Any p outside [0, 1] must raise ValueError."""
    bad_payload = {"history": [
        {"t": 1_775_800_000, "p": 0.7},
        {"t": 1_775_803_600, "p": 1.5},  # invalid
    ]}
    ok_payload = {"history": [
        {"t": 1_775_800_000, "p": 0.3},
        {"t": 1_775_803_600, "p": 0.28},
    ]}
    yes_resp = _mock_response(200, bad_payload)
    no_resp = _mock_response(200, ok_payload)
    patcher, _ = _patch_client_with_responses([yes_resp, no_resp])

    with patcher, pytest.raises(ValueError, match="out of range"):
        fetch_probability_history(minimal_config, interval="1h")


def test_fetch_probability_history_rejects_bad_interval(minimal_config):
    """An unsupported interval string must raise before any HTTP call.

    Note: ``"1m"`` is *valid* on the CLOB (it means one month), so we use a
    deliberately bogus value here.
    """
    with pytest.raises(ValueError, match="interval must be one of"):
        fetch_probability_history(minimal_config, interval="30s")


def test_fetch_market_metadata_happy_path(
    minimal_config,
    sample_gamma_markets_response,
):
    """Gamma /markets returns a list; helper extracts the first element."""
    resp = _mock_response(200, sample_gamma_markets_response)
    patcher, client = _patch_client_with_responses([resp])

    with patcher:
        meta = fetch_market_metadata(minimal_config)

    assert meta["conditionId"] == "0xabc123"
    assert meta["question"] == "Will NFLX beat $0.76 EPS?"
    assert meta["clobTokenIds"] == [
        "111111111111111111111111111111",
        "222222222222222222222222222222",
    ]
    assert client.get.call_count == 1


def test_fetch_market_metadata_rejects_empty_list(minimal_config):
    """An empty Gamma response (``[]``) must raise ValueError."""
    resp = _mock_response(200, [])
    patcher, _ = _patch_client_with_responses([resp])

    with patcher, pytest.raises(ValueError, match="non-empty JSON array"):
        fetch_market_metadata(minimal_config)


# ── live smoke test ──────────────────────────────────────────────────────────


@pytest.mark.network
def test_live_fetch_active_market_1w():
    """Real call to Polymarket CLOB for the currently configured binary market.

    Verifies the end-to-end pipeline against the live API:
    - shape is correct,
    - p_yes + p_no is close to 1 on average,
    - the time range is non-trivial.
    """
    import yaml
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[2] / "config.yaml"
    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    # 1-week range with 60-minute fidelity → ~168 hourly observations.
    df = fetch_probability_history(cfg, interval="1w", fidelity=60)
    assert not df.empty
    assert {"timestamp", "p_yes", "p_no"}.issubset(df.columns)
    assert df["p_yes"].between(0, 1).all()
    assert df["p_no"].between(0, 1).all()
    median_sum = float((df["p_yes"] + df["p_no"]).median())
    assert abs(median_sum - 1.0) < 0.10, f"Median p_yes+p_no = {median_sum:.4f}"
