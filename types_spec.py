from AlgorithmImports import *
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class IntradayBar:
    """Single intraday OHLC snapshot bar used by short-horizon mean reversion."""

    open_px: float
    high_px: float
    low_px: float
    close_px: float


@dataclass(frozen=True)
class FundamentalSnapshot:
    """Point-in-time fundamental metrics for a single equity symbol."""

    sector_code: int
    market_cap: float
    dollar_volume: float
    roe: Optional[float]
    roa: Optional[float]
    gross_margin: Optional[float]
    earning_yield: Optional[float]
    fcf_yield: Optional[float]


@dataclass(frozen=True)
class SleeveOutput:
    """Standardized output contract returned by every alpha sleeve."""

    name: str
    weights: dict[str, float]
    target_vol: float
    diagnostics: dict[str, float]