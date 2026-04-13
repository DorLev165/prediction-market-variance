"""
markets — Registry of Polymarket markets supported by the experiment runner.

Each :class:`Market` carries everything the generic ARDL pipeline needs:
the bin labels and Yes-token IDs (for the multi-token CLOB fetch), the
finite bin edges (for the bin-corrected NewsVar / EV math), the
announcement timestamp, and the Polymarket event URL.

Adding a new market is a one-liner: build a :class:`Market` instance
and call :func:`register`. The Streamlit UI picks up the new entry
automatically via :func:`list_markets`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

MarketType = Literal["scalar", "binary"]


@dataclass(frozen=True)
class Bin:
    """One discrete outcome of a scalar Polymarket market."""

    label: str
    edge_lo: float
    edge_hi: float
    yes_token: str


@dataclass(frozen=True)
class Market:
    """A registered Polymarket market the experiment runner can target."""

    id: str
    name: str
    description: str
    polymarket_url: str
    announcement_utc: pd.Timestamp
    bins: tuple[Bin, ...]
    market_type: MarketType = "scalar"

    @property
    def bin_labels(self) -> list[str]:
        return [b.label for b in self.bins]

    @property
    def bin_edges(self) -> list[float]:
        """Finite bin edges suitable for the bin-corrected variance formula."""
        return [self.bins[0].edge_lo] + [b.edge_hi for b in self.bins]

    @property
    def is_resolved(self) -> bool:
        """True if the BEA / oracle release has already happened."""
        now = pd.Timestamp.now(tz="UTC")
        return self.announcement_utc < now


# ── Registry ────────────────────────────────────────────────────────────────


_REGISTRY: dict[str, Market] = {}


def register(market: Market) -> None:
    if market.id in _REGISTRY:
        raise ValueError(f"market already registered: {market.id}")
    _REGISTRY[market.id] = market


def get(market_id: str) -> Market:
    if market_id not in _REGISTRY:
        raise KeyError(f"unknown market: {market_id}")
    return _REGISTRY[market_id]


def list_markets() -> list[Market]:
    return list(_REGISTRY.values())


# ── Pre-registered markets ──────────────────────────────────────────────────


# US GDP growth — Q1 2026 (live; BEA Q1 advance estimate ~ 30 Apr 2026)
register(Market(
    id="us_gdp_q1_2026",
    name="US GDP growth — Q1 2026",
    description="7-bin scalar market on the BEA Q1 2026 advance GDP estimate.",
    polymarket_url="https://polymarket.com/event/us-gdp-growth-in-q1-2026",
    announcement_utc=pd.Timestamp("2026-04-30T12:30:00Z"),
    bins=(
        Bin("<1.0%",   0.5, 1.0, "25390561232626097563943253274844960304736612225523955854268640501555880822189"),
        Bin("1.0-1.5%", 1.0, 1.5, "76166318607448739120397461324463958137448578261884289535483817031186102931379"),
        Bin("1.5-2.0%", 1.5, 2.0, "4308123005073980664178400109363914397836898263852913629995172670320641056496"),
        Bin("2.0-2.5%", 2.0, 2.5, "62741540586810785796611679100995722865508821499319734929274882283929330917217"),
        Bin("2.5-3.0%", 2.5, 3.0, "68506853364364663519695058075680145988303468158608666604565985477228965972050"),
        Bin("3.0-3.5%", 3.0, 3.5, "63947883959641335451072695790413962116558082302037547590881092469642743516211"),
        Bin(">=3.5%",   3.5, 4.0, "92985525812362612584509867415467136703806461559766436088829522319853733528272"),
    ),
))


# US GDP growth — Q4 2025 (resolved on 2026-01-29; resolved bin 1.0–1.5%)
register(Market(
    id="us_gdp_q4_2025",
    name="US GDP growth — Q4 2025",
    description="7-bin scalar market on the BEA Q4 2025 advance GDP estimate (resolved 1.0–1.5%).",
    polymarket_url="https://polymarket.com/event/us-gdp-growth-in-q4-2025",
    announcement_utc=pd.Timestamp("2026-01-29T13:30:00Z"),
    bins=(
        Bin("<1.0%",   0.5, 1.0, "108109840601795668533298198209526209639420920608144596056834106701952879117953"),
        Bin("1.0-1.5%", 1.0, 1.5, "30562286811855700035900993712827264386249573536460884445334907437246451703247"),
        Bin("1.5-2.0%", 1.5, 2.0, "1041038790334709164776836936604244352070959549679439959110908925224906154504"),
        Bin("2.0-2.5%", 2.0, 2.5, "109904554056935272169730378752283666222957145423330594737040772648673696893983"),
        Bin("2.5-3.0%", 2.5, 3.0, "60265216351447494075409855233645057033695673889295492647790321229267332701037"),
        Bin("3.0-3.5%", 3.0, 3.5, "108257272430122135280419956220074999273962996588297256824541952787168506122134"),
        Bin(">=3.5%",   3.5, 4.0, "54680412531366307006412039119846609057746833459452699789103723102102621060411"),
    ),
))


# US GDP growth — Q3 2025 (resolved 2025-10-30; resolved bin >=3.5%)
register(Market(
    id="us_gdp_q3_2025",
    name="US GDP growth — Q3 2025",
    description="7-bin scalar market on the BEA Q3 2025 advance GDP estimate (resolved >=3.5%).",
    polymarket_url="https://polymarket.com/event/us-gdp-growth-in-q3-2025",
    announcement_utc=pd.Timestamp("2025-10-30T12:30:00Z"),
    bins=(
        Bin("<1.0%",   0.5, 1.0, "79756197084902875974372518156349861528844462636347666563630807780369034250323"),
        Bin("1.0-1.5%", 1.0, 1.5, "100678833157560128049756251694929249304978176924662786522786770928748231538097"),
        Bin("1.5-2.0%", 1.5, 2.0, "73331308386937789618568580311418017345110265134932966932072761698330355802454"),
        Bin("2.0-2.5%", 2.0, 2.5, "34099932636936296780581170908145896988355877946166705423254233255467566016023"),
        Bin("2.5-3.0%", 2.5, 3.0, "42083095572497766353379054811299951263896978439575982595859812122606038826307"),
        Bin("3.0-3.5%", 3.0, 3.5, "96617501849901253342416312851547116311193694111739432383593943074736796975295"),
        Bin(">=3.5%",   3.5, 4.0, "51397787889861007574966422412954690170622500278690053953286723506095597909582"),
    ),
))


# GDP growth in 2025 — annual (resolved 2026-01-29; resolved bin 2.0–2.5%)
register(Market(
    id="us_gdp_annual_2025",
    name="GDP growth in 2025 (annual)",
    description="6-bin scalar market on full-year 2025 GDP growth (resolved 2.0–2.5%).",
    polymarket_url="https://polymarket.com/event/gdp-growth-in-2025",
    announcement_utc=pd.Timestamp("2026-01-29T13:30:00Z"),
    bins=(
        Bin("<0.5%",   0.0, 0.5, "93236282658111979159320180999275225033025321083005329766677547768290977760323"),
        Bin("0.5-1.0%", 0.5, 1.0, "52050746234342662722944164611770366361356411537116700536699714495312321351266"),
        Bin("1.0-1.5%", 1.0, 1.5, "90516619390494457851160289611234777024586620796413226659482210307129605212267"),
        Bin("1.5-2.0%", 1.5, 2.0, "64636956979664924281112632890582512477072568746251062499472746167647547057659"),
        Bin("2.0-2.5%", 2.0, 2.5, "82061785917705076236548898020239512245804081718353415437404593579600471547046"),
        Bin(">2.5%",    2.5, 3.0, "53878687881372296840643404422879609046161113624304869713031188462369519751462"),
    ),
))
