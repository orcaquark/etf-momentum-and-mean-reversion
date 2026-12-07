from AlgorithmImports import *
from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
# Universe & Asset-Class Mapping (v5 Zero-Margin Dual-Momentum + Expanded MR)
#   - 8 liquid Macro ETFs across 4 orthogonal classes (all pre-2010 inception)
#   - 7 liquid MR ETFs (5 US Equity + TLT/IAU safe-haven mean reversion)
#   - Long-only, MAX_NET_LONG = 1.00 -> $0 margin debit, 0 ShortCaps, full BIL carry
# =============================================================================
ASSET_CLASSES: tuple[str, ...] = ("Equity", "Rates", "Commodity", "FX")

EQUITY_TICKERS: tuple[str, ...] = ("SCHX", "SCHG", "EFA")
RATES_TICKERS: tuple[str, ...] = ("TLT", "IEF")
COMMODITY_TICKERS: tuple[str, ...] = ("IAU", "DBC")
FX_TICKERS: tuple[str, ...] = ("UUP",)

MACRO_TICKERS: tuple[str, ...] = (
    EQUITY_TICKERS
    + RATES_TICKERS
    + COMMODITY_TICKERS
    + FX_TICKERS
)
MR_TICKERS: tuple[str, ...] = ("SCHX", "SCHG", "SCHA", "XLF", "XLV", "TLT", "IAU")
MR_NON_EQUITY_TICKERS: tuple[str, ...] = ("TLT", "IAU")
RISK_TICKERS: tuple[str, ...] = MACRO_TICKERS + tuple(
    t for t in MR_TICKERS if t not in MACRO_TICKERS
)
CASH_TICKER: str = "BIL"
ALL_TICKERS: tuple[str, ...] = RISK_TICKERS + (CASH_TICKER,)

ASSET_CLASS_BY_TICKER: dict[str, str] = {
    "SCHX": "Equity",
    "SCHG": "Equity",
    "EFA": "Equity",
    "TLT": "Rates",
    "IEF": "Rates",
    "IAU": "Commodity",
    "DBC": "Commodity",
    "UUP": "FX",
}

# =============================================================================
# Asset-Class Budgets (Retained for Risk/Schema Compatibility)
# =============================================================================
BASE_BUDGETS: dict[str, float] = {
    "Equity": 0.40,
    "Rates": 0.25,
    "Commodity": 0.20,
    "FX": 0.15,
}

MAX_BUDGETS: dict[str, float] = {
    "Equity": 0.60,
    "Rates": 0.45,
    "Commodity": 0.40,
    "FX": 0.30,
}

SHORT_DEADZONES: dict[str, float] = {
    "Equity": -1.00,
    "Rates": -1.00,
    "Commodity": -1.00,
    "FX": -1.00,
}

SHORT_MULTIPLIERS: dict[str, float] = {
    "Equity": 0.00,
    "Rates": 0.00,
    "Commodity": 0.00,
    "FX": 0.00,
}

# =============================================================================
# Sleeve 1: Monthly Concentrated Dual-Momentum Constants (v5)
# =============================================================================
TSMOM_LOOKBACKS: tuple[int, ...] = (21, 63, 126, 252)
TSMOM_TANH_SCALE: float = 2.0
MA_LOOKBACKS: tuple[int, ...] = (50, 100, 200)
MA_TANH_SCALE: float = 1.5
TSMOM_WEIGHT: float = 0.50
MA_WEIGHT: float = 0.50

RS_LOOKBACK: int = 126
RS_SKIP: int = 21
RS_TILT_MIN: float = 0.75
RS_TILT_MAX: float = 1.25

ACTIVE_SIGNAL_THRESHOLD: float = 0.05
MACRO_TOP_N: int = 3
MACRO_MAX_PER_CLASS: int = 1
MACRO_TARGET_VOL: float = 0.14
MACRO_MAX_GROSS: float = 1.00
FAST_DERISK_VOL_RATIO: float = 1.50
PORTFOLIO_FAST_DERISK_RATIO: float = 1.50
FAST_DERISK_COOLDOWN_DAYS: int = 5
FAST_DERISK_MIN_SCALE: float = 0.50

# =============================================================================
# Risk Engine, Covariance & Volatility Constants
# =============================================================================
TRADING_DAYS_PER_YEAR: int = 252
EWMA_FAST_SPAN: int = 21
EWMA_SLOW_SPAN: int = 63
EWMA_MIN_PERIODS: int = 21
COV_SHRINKAGE: float = 0.20
COV_MIN_DIAG: float = 1e-12
ERC_MAX_ITER: int = 500
ERC_TOL: float = 1e-8
VOL_FLOOR: float = 1e-6

# =============================================================================
# Sleeve 2: Expanded Short-Horizon Mean Reversion Constants (v5)
# =============================================================================
MR_TARGET_VOL: float = 0.14
MR_MAX_TICKER_WEIGHT: float = 0.35
MR_MAX_GROSS: float = 0.90
IBS_ENTRY: float = 0.15
RSI2_PERIOD: int = 2
RSI2_ENTRY: float = 10.0
IBS_EXIT: float = 0.75
MAX_HOLD_DAYS: int = 5
ENTRY_VOL_RATIO_MAX: float = 1.15
EXIT_VOL_RATIO_MAX: float = 1.40
SPY_SMA_PERIOD: int = 200
MR_VOL_LOOKBACK: int = 21
IBS_RANGE_FLOOR: float = 1e-6
MR_LONG_ONLY: bool = True
MR_SHORT_MULTIPLIER: float = 0.00

# =============================================================================
# Sleeve 3: Disabled for $10k Reg T (Retained for Schema Compatibility)
# =============================================================================
XS_UNIVERSE_SIZE: int = 150
XS_MIN_PRICE: float = 10.0
XS_MIN_DOLLAR_VOLUME: float = 50_000_000.0
XS_MIN_MARKET_CAP: float = 5_000_000_000.0
XS_MIN_SECTOR_STOCKS: int = 5
XS_MIN_HISTORY_DAYS: int = 253

XS_MOM_LONG_LB: int = 252
XS_MOM_MED_LB: int = 126
XS_MOM_SKIP: int = 21
XS_FIP_LOOKBACK: int = 126
XS_SMA_PERIOD: int = 200
XS_ENTRY_SMA_FILTER: bool = False
XS_VOL_LOOKBACK: int = 63
XS_VOL_WEIGHT_POWER: float = 0.65
XS_BETA_LOOKBACK: int = 63

XS_W_MOM: float = 0.50
XS_W_QUALITY: float = 0.50
XS_SECTOR_BLEND: float = 0.40
XS_Z_CLIP: float = 3.0

XS_LONG_COUNT: int = 25
XS_HOLD_RANK_BUFFER: int = 55
XS_MAX_PER_SECTOR: int = 8
XS_LONG_GROSS: float = 0.50
XS_BETA_HEDGE_RATIO: float = 1.00
XS_TECH_HEDGE_SHRINK: float = 0.40
XS_QQQ_HEDGE_MIN_RATIO: float = -0.25
XS_QQQ_HEDGE_MAX_RATIO: float = 0.25
XS_HEDGE_TICKER: str = "SCHX"
XS_TECH_HEDGE_TICKER: str = "SCHG"
XS_HEDGE_TICKERS: tuple[str, ...] = ("SCHX", "SCHG")

XS_TARGET_VOL: float = 0.05
XS_MAX_GROSS: float = 1.00
XS_MAX_STOCK_WEIGHT: float = 0.045
XS_COV_SHRINKAGE: float = 0.25
XS_STOCK_BAND: float = 0.008
XS_MIN_TRADE_WEIGHT: float = 0.005

# =============================================================================
# Portfolio Allocator & Zero-Margin Cash Constants (v5 $10k-Native)
# =============================================================================
PORTFOLIO_TARGET_VOL: float = 0.14
MIN_PORT_VOL: float = 0.05
ASSET_MIN_WEIGHT: float = 0.00
ASSET_MAX_WEIGHT: float = 0.40
MR_ASSET_MAX_WEIGHT: float = 0.45
MAX_NET_SHORT: float = 0.00
MAX_NET_LONG: float = 1.00
MAX_GROSS: float = 1.00
CASH_BUFFER: float = 0.02
BAND: float = 0.05
CAP_DRIFT_TOL: float = 0.03
SHORT_COLLATERAL_RATE: float = 0.10
MAX_BORROW_FEE_RATE: float = 0.03
SHORTABLE_QTY_BUFFER: float = 0.95

# =============================================================================
# LEAN Runtime, IBKR Pro Tiered ($10k) Friction & Holdout Protocol Constants
# =============================================================================
STARTING_CASH: int = 10_000
LEVERAGE: float = 2.0
BENCHMARK: str = "SCHX"
USE_MACRO: bool = True
USE_MR: bool = True
USE_XS: bool = False
TRAIN_START: str = "2012-01-03"
TRAIN_END: str = "2024-12-30"
WINDOW_C_LOCKED_START: str = "2025-01-02"
WINDOW_C_END: str = "2026-12-03"
RUN_WINDOW_C: bool = True
MARGIN_SPREAD_BPS: float = 150.0
MARGIN_SPREAD_RATE: float = 0.015

TBILL_RATE_BY_YEAR: dict[int, float] = {
    2012: 0.0009,
    2013: 0.0006,
    2014: 0.0003,
    2015: 0.0005,
    2016: 0.0032,
    2017: 0.0093,
    2018: 0.0194,
    2019: 0.0206,
    2020: 0.0035,
    2021: 0.0005,
    2022: 0.0202,
    2023: 0.0507,
    2024: 0.0500,
    2025: 0.0425,
    2026: 0.0400,
}


def _default_asset_class_by_ticker() -> dict[str, str]:
    return dict(ASSET_CLASS_BY_TICKER)


def _default_base_budgets() -> dict[str, float]:
    return dict(BASE_BUDGETS)


def _default_max_budgets() -> dict[str, float]:
    return dict(MAX_BUDGETS)


def _default_short_deadzones() -> dict[str, float]:
    return dict(SHORT_DEADZONES)


def _default_short_multipliers() -> dict[str, float]:
    return dict(SHORT_MULTIPLIERS)


def _default_tbill_rate_by_year() -> dict[int, float]:
    return dict(TBILL_RATE_BY_YEAR)


@dataclass(frozen=True)
class PathBConfig:
    """Frozen configuration contract for v5 Zero-Margin Dual-Momentum + Expanded MR."""

    asset_classes: tuple[str, ...] = ASSET_CLASSES
    equity_tickers: tuple[str, ...] = EQUITY_TICKERS
    rates_tickers: tuple[str, ...] = RATES_TICKERS
    commodity_tickers: tuple[str, ...] = COMMODITY_TICKERS
    fx_tickers: tuple[str, ...] = FX_TICKERS
    macro_tickers: tuple[str, ...] = MACRO_TICKERS
    mr_tickers: tuple[str, ...] = MR_TICKERS
    mr_non_equity_tickers: tuple[str, ...] = MR_NON_EQUITY_TICKERS
    risk_tickers: tuple[str, ...] = RISK_TICKERS
    cash_ticker: str = CASH_TICKER
    all_tickers: tuple[str, ...] = ALL_TICKERS
    asset_class_by_ticker: dict[str, str] = field(
        default_factory=_default_asset_class_by_ticker
    )

    base_budgets: dict[str, float] = field(default_factory=_default_base_budgets)
    max_budgets: dict[str, float] = field(default_factory=_default_max_budgets)
    short_deadzones: dict[str, float] = field(default_factory=_default_short_deadzones)
    short_multipliers: dict[str, float] = field(
        default_factory=_default_short_multipliers
    )

    tsmom_lookbacks: tuple[int, ...] = TSMOM_LOOKBACKS
    tsmom_tanh_scale: float = TSMOM_TANH_SCALE
    ma_lookbacks: tuple[int, ...] = MA_LOOKBACKS
    ma_tanh_scale: float = MA_TANH_SCALE
    tsmom_weight: float = TSMOM_WEIGHT
    ma_weight: float = MA_WEIGHT
    rs_lookback: int = RS_LOOKBACK
    rs_skip: int = RS_SKIP
    rs_tilt_min: float = RS_TILT_MIN
    rs_tilt_max: float = RS_TILT_MAX
    active_signal_threshold: float = ACTIVE_SIGNAL_THRESHOLD
    macro_top_n: int = MACRO_TOP_N
    macro_max_per_class: int = MACRO_MAX_PER_CLASS
    macro_target_vol: float = MACRO_TARGET_VOL
    macro_max_gross: float = MACRO_MAX_GROSS
    fast_derisk_vol_ratio: float = FAST_DERISK_VOL_RATIO
    portfolio_fast_derisk_ratio: float = PORTFOLIO_FAST_DERISK_RATIO
    fast_derisk_cooldown_days: int = FAST_DERISK_COOLDOWN_DAYS
    fast_derisk_min_scale: float = FAST_DERISK_MIN_SCALE

    trading_days_per_year: int = TRADING_DAYS_PER_YEAR
    ewma_fast_span: int = EWMA_FAST_SPAN
    ewma_slow_span: int = EWMA_SLOW_SPAN
    ewma_min_periods: int = EWMA_MIN_PERIODS
    cov_shrinkage: float = COV_SHRINKAGE
    cov_min_diag: float = COV_MIN_DIAG
    erc_max_iter: int = ERC_MAX_ITER
    erc_tol: float = ERC_TOL
    vol_floor: float = VOL_FLOOR

    mr_target_vol: float = MR_TARGET_VOL
    mr_max_ticker_weight: float = MR_MAX_TICKER_WEIGHT
    mr_max_gross: float = MR_MAX_GROSS
    ibs_entry: float = IBS_ENTRY
    rsi2_period: int = RSI2_PERIOD
    rsi2_entry: float = RSI2_ENTRY
    ibs_exit: float = IBS_EXIT
    max_hold_days: int = MAX_HOLD_DAYS
    entry_vol_ratio_max: float = ENTRY_VOL_RATIO_MAX
    exit_vol_ratio_max: float = EXIT_VOL_RATIO_MAX
    spy_sma_period: int = SPY_SMA_PERIOD
    mr_vol_lookback: int = MR_VOL_LOOKBACK
    ibs_range_floor: float = IBS_RANGE_FLOOR
    mr_long_only: bool = MR_LONG_ONLY
    mr_short_multiplier: float = MR_SHORT_MULTIPLIER

    xs_universe_size: int = XS_UNIVERSE_SIZE
    xs_min_price: float = XS_MIN_PRICE
    xs_min_dollar_volume: float = XS_MIN_DOLLAR_VOLUME
    xs_min_market_cap: float = XS_MIN_MARKET_CAP
    xs_min_sector_stocks: int = XS_MIN_SECTOR_STOCKS
    xs_min_history_days: int = XS_MIN_HISTORY_DAYS
    xs_mom_long_lb: int = XS_MOM_LONG_LB
    xs_mom_med_lb: int = XS_MOM_MED_LB
    xs_mom_skip: int = XS_MOM_SKIP
    xs_fip_lookback: int = XS_FIP_LOOKBACK
    xs_sma_period: int = XS_SMA_PERIOD
    xs_entry_sma_filter: bool = XS_ENTRY_SMA_FILTER
    xs_vol_lookback: int = XS_VOL_LOOKBACK
    xs_vol_weight_power: float = XS_VOL_WEIGHT_POWER
    xs_beta_lookback: int = XS_BETA_LOOKBACK
    xs_w_mom: float = XS_W_MOM
    xs_w_quality: float = XS_W_QUALITY
    xs_sector_blend: float = XS_SECTOR_BLEND
    xs_z_clip: float = XS_Z_CLIP
    xs_long_count: int = XS_LONG_COUNT
    xs_hold_rank_buffer: int = XS_HOLD_RANK_BUFFER
    xs_max_per_sector: int = XS_MAX_PER_SECTOR
    xs_long_gross: float = XS_LONG_GROSS
    xs_beta_hedge_ratio: float = XS_BETA_HEDGE_RATIO
    xs_tech_hedge_shrink: float = XS_TECH_HEDGE_SHRINK
    xs_qqq_hedge_min_ratio: float = XS_QQQ_HEDGE_MIN_RATIO
    xs_qqq_hedge_max_ratio: float = XS_QQQ_HEDGE_MAX_RATIO
    xs_hedge_ticker: str = XS_HEDGE_TICKER
    xs_tech_hedge_ticker: str = XS_TECH_HEDGE_TICKER
    xs_hedge_tickers: tuple[str, ...] = XS_HEDGE_TICKERS
    xs_target_vol: float = XS_TARGET_VOL
    xs_max_gross: float = XS_MAX_GROSS
    xs_max_stock_weight: float = XS_MAX_STOCK_WEIGHT
    xs_cov_shrinkage: float = XS_COV_SHRINKAGE
    xs_stock_band: float = XS_STOCK_BAND
    xs_min_trade_weight: float = XS_MIN_TRADE_WEIGHT

    portfolio_target_vol: float = PORTFOLIO_TARGET_VOL
    min_port_vol: float = MIN_PORT_VOL
    asset_min_weight: float = ASSET_MIN_WEIGHT
    asset_max_weight: float = ASSET_MAX_WEIGHT
    mr_asset_max_weight: float = MR_ASSET_MAX_WEIGHT
    max_net_short: float = MAX_NET_SHORT
    max_net_long: float = MAX_NET_LONG
    max_gross: float = MAX_GROSS
    cash_buffer: float = CASH_BUFFER
    band: float = BAND
    cap_drift_tol: float = CAP_DRIFT_TOL
    short_collateral_rate: float = SHORT_COLLATERAL_RATE
    max_borrow_fee_rate: float = MAX_BORROW_FEE_RATE
    shortable_qty_buffer: float = SHORTABLE_QTY_BUFFER

    starting_cash: int = STARTING_CASH
    leverage: float = LEVERAGE
    benchmark: str = BENCHMARK
    use_macro: bool = USE_MACRO
    use_mr: bool = USE_MR
    use_xs: bool = USE_XS
    train_start: str = TRAIN_START
    train_end: str = TRAIN_END
    window_c_locked_start: str = WINDOW_C_LOCKED_START
    window_c_end: str = WINDOW_C_END
    run_window_c: bool = RUN_WINDOW_C
    margin_spread_bps: float = MARGIN_SPREAD_BPS
    margin_spread_rate: float = MARGIN_SPREAD_RATE
    tbill_rate_by_year: dict[int, float] = field(
        default_factory=_default_tbill_rate_by_year
    )

    def tickers_by_class(self) -> dict[str, tuple[str, ...]]:
        """Return mapping from asset-class name to its Macro ticker tuple."""
        grouped: dict[str, list[str]] = {cls_name: [] for cls_name in self.asset_classes}
        for ticker in self.macro_tickers:
            cls_name = self.asset_class_by_ticker[ticker]
            grouped[cls_name].append(ticker)
        return {cls_name: tuple(t_list) for cls_name, t_list in grouped.items()}


def validate_config(cfg: Optional[PathBConfig] = None) -> None:
    """Validate budget sums, factor weights, reachability, and universe invariants."""
    c = PathBConfig() if cfg is None else cfg

    assert set(c.base_budgets.keys()) == set(c.asset_classes)
    assert abs(sum(float(v) for v in c.base_budgets.values()) - 1.0) <= 1e-12
    assert set(c.max_budgets.keys()) == set(c.asset_classes)
    assert set(c.short_deadzones.keys()) == set(c.asset_classes)
    assert set(c.short_multipliers.keys()) == set(c.asset_classes)
    for cls_name in c.asset_classes:
        assert 0.0 < float(c.base_budgets[cls_name]) <= float(c.max_budgets[cls_name]) <= 1.0
        assert 0.0 <= float(c.short_multipliers[cls_name]) <= 1.0

    assert c.min_port_vol > 0.0
    assert c.macro_top_n >= 1 and c.macro_max_per_class >= 1
    assert c.macro_max_gross <= c.max_gross + 1e-12
    assert c.ma_tanh_scale > 0.0 and c.tsmom_tanh_scale > 0.0
    assert c.fast_derisk_vol_ratio > 1.0 and c.portfolio_fast_derisk_ratio > 1.0
    assert c.fast_derisk_cooldown_days >= 0
    assert 0.0 < c.fast_derisk_min_scale <= 1.0
    assert 0.0 <= c.cap_drift_tol <= 0.08

    macro_set = set(c.macro_tickers)
    mr_set = set(c.mr_tickers)
    risk_set = set(c.risk_tickers)
    assert len(c.macro_tickers) == len(macro_set) and len(macro_set) >= 6
    assert risk_set == macro_set | mr_set
    assert set(c.mr_non_equity_tickers).issubset(mr_set)
    assert set(c.asset_class_by_ticker.keys()) == macro_set
    assert set(c.asset_class_by_ticker.values()) == set(c.asset_classes)
    assert c.cash_ticker not in risk_set
    assert c.benchmark in macro_set and c.benchmark in mr_set
    assert set(c.xs_hedge_tickers).issubset(risk_set)
    assert c.xs_hedge_ticker in c.xs_hedge_tickers
    assert c.xs_tech_hedge_ticker in c.xs_hedge_tickers
    assert set(c.all_tickers) == risk_set | {c.cash_ticker}

    assert c.xs_universe_size >= 100
    assert c.xs_min_price > 0.0 and c.xs_min_dollar_volume > 0.0 and c.xs_min_market_cap > 0.0
    assert c.xs_min_history_days >= c.xs_mom_long_lb + 1
    assert c.xs_mom_long_lb > c.xs_mom_med_lb > c.xs_mom_skip > 0
    assert c.xs_sma_period >= 50
    assert 0.0 <= c.xs_vol_weight_power <= 1.5
    assert abs(float(c.xs_w_mom) + float(c.xs_w_quality) - 1.0) <= 1e-12
    assert 0.0 <= c.xs_sector_blend <= 1.0
    assert 10 <= c.xs_long_count <= c.xs_hold_rank_buffer < c.xs_universe_size
    assert 2 <= c.xs_max_per_sector <= c.xs_long_count
    assert 0.0 < c.xs_long_gross <= 1.0
    assert 0.0 <= c.xs_beta_hedge_ratio <= 1.0
    assert 0.0 <= c.xs_tech_hedge_shrink <= 1.0
    assert c.xs_qqq_hedge_min_ratio <= 0.0 <= c.xs_qqq_hedge_max_ratio
    assert 0.0 < c.xs_max_stock_weight <= 0.10
    assert 0.0 < c.xs_max_gross <= c.max_gross
    assert 0.0 < c.xs_target_vol <= c.portfolio_target_vol
    assert 0.0 <= c.xs_min_trade_weight <= c.xs_stock_band < c.xs_max_stock_weight
    assert 0.0 <= c.short_collateral_rate <= 1.0

    assert c.use_macro or c.use_mr or c.use_xs
    assert c.leverage >= c.max_gross + c.cap_drift_tol
    assert c.train_start < c.train_end < c.window_c_locked_start < c.window_c_end
    assert set(range(2012, 2027)).issubset(set(c.tbill_rate_by_year.keys()))