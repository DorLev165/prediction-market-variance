"""
config — YAML load + active-event resolver.

Role
----
Loads ``config.yaml`` and resolves the active event entry from
``event_ticker_map`` into the ``polymarket`` and ``stock`` blocks so that
downstream modules can keep reading ``cfg["polymarket"]["token_id_yes"]``
and ``cfg["stock"]["ticker"]`` as before. This indirection lets users
swap the target event by editing a single ``active_event_id`` field
without touching any Python code (D-027).

Design decisions
----------------
- **D-027** — Per-event fields (``market_condition_id``, ``token_id_yes``,
  ``token_id_no``, ``eps_threshold``, ``ticker``, ``announcement_time``,
  ``market_type``, ``description``) live inside each ``event_ticker_map``
  entry. A top-level ``active_event_id`` string selects which entry is
  active for the current run. :func:`resolve_active_event` merges the
  selected entry's polymarket-relevant fields into ``cfg["polymarket"]``
  and its ``ticker`` into ``cfg["stock"]``, and exposes the active event
  under a fresh ``cfg["active_event"]`` key.

Implemented in: Phase 4
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


# Fields that live on each event entry and belong on ``cfg["polymarket"]``
# after resolution.
_POLYMARKET_EVENT_FIELDS: tuple[str, ...] = (
    "market_condition_id",
    "token_id_yes",
    "token_id_no",
    "eps_threshold",
)

# Fields that every event entry must declare.
_REQUIRED_EVENT_FIELDS: tuple[str, ...] = (
    "event_id",
    "ticker",
    "description",
    "announcement_time",
    "market_type",
    "market_condition_id",
    "token_id_yes",
    "token_id_no",
)


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load ``config.yaml`` and return the active-event-resolved config.

    Equivalent to :func:`yaml.safe_load` followed by
    :func:`resolve_active_event`. This is the only entry point Phase 4
    modules should use to read the config.

    Args:
        path: Path to the YAML file.

    Returns:
        A resolved config dict — a deep copy of the raw YAML with the
        active event's fields injected into ``cfg["polymarket"]`` and
        ``cfg["stock"]``, plus a new top-level ``cfg["active_event"]``
        key that holds the full active event entry.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: On any resolver error (see :func:`resolve_active_event`).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return resolve_active_event(raw)


def resolve_active_event(cfg: dict) -> dict:
    """Merge the active event's fields into ``polymarket`` and ``stock``.

    Does not mutate the input ``cfg``; returns a deep copy.

    Args:
        cfg: Raw config dict (as parsed from ``config.yaml``). Must contain
            ``active_event_id`` and a non-empty ``event_ticker_map`` list.

    Returns:
        A resolved config dict with:

        - ``cfg["polymarket"]`` containing every original polymarket key
          plus ``market_condition_id``, ``token_id_yes``, ``token_id_no``,
          and (if present) ``eps_threshold`` from the active event entry.
        - ``cfg["stock"]["ticker"]`` set to the active event's ``ticker``.
        - A new top-level ``cfg["active_event"]`` key holding a deep copy
          of the full active event entry (pipeline uses
          ``announcement_time`` and ``market_type`` from here).

    Raises:
        ValueError: If ``active_event_id`` is missing, if
            ``event_ticker_map`` is missing or empty, if the requested
            ``event_id`` does not exist in the map, if any event entry is
            missing a required field, or if a per-event field would
            conflict with an existing polymarket block entry.
    """
    out = copy.deepcopy(cfg)

    active_id = out.get("active_event_id")
    if not active_id or not isinstance(active_id, str):
        raise ValueError(
            "cfg.active_event_id must be a non-empty string "
            "(example: active_event_id: \"nflx_q1_2026\")"
        )

    events = out.get("event_ticker_map")
    if not events or not isinstance(events, list):
        raise ValueError(
            "cfg.event_ticker_map must be a non-empty list of event entries"
        )

    # Validate every entry once so typos surface at load time rather than
    # on a silent swap to a broken entry.
    seen_ids: set[str] = set()
    for i, entry in enumerate(events):
        if not isinstance(entry, dict):
            raise ValueError(
                f"event_ticker_map[{i}] must be a dict, got {type(entry).__name__}"
            )
        missing = [k for k in _REQUIRED_EVENT_FIELDS if k not in entry]
        if missing:
            raise ValueError(
                f"event_ticker_map[{i}] (event_id="
                f"{entry.get('event_id', '?')!r}) missing required fields: "
                f"{missing}"
            )
        eid = entry["event_id"]
        if eid in seen_ids:
            raise ValueError(
                f"duplicate event_id {eid!r} in event_ticker_map"
            )
        seen_ids.add(eid)

    matches = [e for e in events if e["event_id"] == active_id]
    if not matches:
        known = [e["event_id"] for e in events]
        raise ValueError(
            f"active_event_id={active_id!r} not found in event_ticker_map; "
            f"known event_ids: {known}"
        )
    active = copy.deepcopy(matches[0])

    # Merge polymarket-relevant event fields into cfg["polymarket"].
    pm_block = out.setdefault("polymarket", {})
    if not isinstance(pm_block, dict):
        raise ValueError(
            f"cfg.polymarket must be a dict, got {type(pm_block).__name__}"
        )
    for field in _POLYMARKET_EVENT_FIELDS:
        if field not in active:
            continue  # eps_threshold may be absent for scalar markets
        if field in pm_block and pm_block[field] != active[field]:
            raise ValueError(
                f"cfg.polymarket.{field}={pm_block[field]!r} conflicts with "
                f"event {active_id!r} value {active[field]!r}; remove the "
                f"polymarket-block override to let the active event set it"
            )
        pm_block[field] = active[field]

    # Inject the active ticker into cfg["stock"].
    stock_block = out.setdefault("stock", {})
    if not isinstance(stock_block, dict):
        raise ValueError(
            f"cfg.stock must be a dict, got {type(stock_block).__name__}"
        )
    stock_ticker = stock_block.get("ticker")
    if stock_ticker is not None and stock_ticker != active["ticker"]:
        raise ValueError(
            f"cfg.stock.ticker={stock_ticker!r} conflicts with event "
            f"{active_id!r} ticker {active['ticker']!r}; remove the "
            f"stock-block override to let the active event set it"
        )
    stock_block["ticker"] = active["ticker"]

    # Expose the full active event under a dedicated key for the pipeline.
    out["active_event"] = active

    logger.info(
        "config: active_event_id=%s ticker=%s announcement=%s market_type=%s",
        active["event_id"],
        active["ticker"],
        active["announcement_time"],
        active["market_type"],
    )
    return out
