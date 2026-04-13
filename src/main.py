"""
main — Phase 4 CLI entry point.

Role
----
Single-command driver that loads ``config.yaml``, runs the full ARDL
pipeline for the active event, and writes every artifact under
``outputs/<event_id>/<timestamp>/``.

Usage
-----
    python -m src.main
    python -m src.main --config path/to/other.yaml
    python -m src.main --event aapl_q2_2026    # override active_event_id
    python -m src.main --format csv            # override cfg.output.format
    python -m src.main --no-plots              # skip plot generation
    python -m src.main --anchor announcement   # production anchor
    python -m src.main --dry-run               # load + resolve, no pipeline

Exit codes
----------
    0  success
    1  config error (missing file, invalid YAML, resolver error)
    2  pipeline runtime error (data fetch, feature build, or fit failure)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.pipeline import run_pipeline
from src.report import write_report
from src.utils.config import load_config

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polymarket-ardl",
        description=(
            "Run the Polymarket News-Variance ARDL pipeline end-to-end. "
            "Reads active_event_id from config.yaml unless overridden."
        ),
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the config YAML file (default: config.yaml).",
    )
    parser.add_argument(
        "--event",
        default=None,
        help=(
            "Override cfg.active_event_id for this run. Must match an "
            "event_id already listed in event_ticker_map."
        ),
    )
    parser.add_argument(
        "--format",
        choices=["csv", "latex", "both"],
        default=None,
        help="Override cfg.output.format for this run.",
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Override cfg.output.root_dir for this run.",
    )
    parser.add_argument(
        "--anchor",
        choices=["sliding_now", "announcement"],
        default="sliding_now",
        help="TimeGrid anchor mode (default: sliding_now, the dev default).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation (still writes tables and summary).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Load and resolve the config, log the active event, but do "
            "not run the pipeline or write any files."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Root logger level (default: INFO).",
    )
    return parser


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code.

    Args:
        argv: Override for ``sys.argv[1:]`` (used by tests).

    Returns:
        ``0`` on success, ``1`` on config error, ``2`` on pipeline error.
    """
    args = _build_parser().parse_args(argv)
    _configure_logging(args.log_level)

    # ── Phase 1: load + resolve config ──────────────────────────────
    try:
        cfg = load_config(args.config)
    except FileNotFoundError as exc:
        logger.error("config: %s", exc)
        return 1
    except ValueError as exc:
        logger.error("config resolver failed: %s", exc)
        return 1

    if args.event is not None:
        if args.event != cfg["active_event_id"]:
            logger.info(
                "CLI --event override: %s -> %s",
                cfg["active_event_id"], args.event,
            )
            # Rebuild the resolved config against the overridden id.
            from src.utils.config import resolve_active_event

            # Recover the original (pre-resolution) cfg dict to avoid
            # leaking the previously-injected polymarket fields into the
            # conflict check. We simply re-read the file.
            import yaml
            with open(args.config, encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            raw["active_event_id"] = args.event
            try:
                cfg = resolve_active_event(raw)
            except ValueError as exc:
                logger.error("config resolver failed for --event override: %s", exc)
                return 1

    if args.format is not None:
        cfg.setdefault("output", {})["format"] = args.format
    if args.root_dir is not None:
        cfg.setdefault("output", {})["root_dir"] = args.root_dir
    if args.no_plots:
        cfg.setdefault("output", {})["save_plots"] = False

    active = cfg.get("active_event", {})
    logger.info(
        "resolved: event_id=%s ticker=%s market_type=%s announcement=%s",
        active.get("event_id"),
        active.get("ticker"),
        active.get("market_type"),
        active.get("announcement_time"),
    )

    if args.dry_run:
        logger.info("dry-run: skipping pipeline and report (exit 0)")
        return 0

    # ── Phase 2: run pipeline + write report ────────────────────────
    try:
        result = run_pipeline(cfg, anchor=args.anchor)
    except Exception as exc:  # broad catch — main is the top-level boundary
        logger.exception("pipeline run failed: %s", exc)
        return 2

    try:
        artifacts = write_report(result, root_dir=args.root_dir)
    except Exception as exc:  # broad catch — reporting is the last stage
        logger.exception("report writing failed: %s", exc)
        return 2

    logger.info("done — artifacts in %s", artifacts.run_dir)
    # Print the run dir to stdout so shell scripts can capture it.
    print(str(artifacts.run_dir))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
