from AlgorithmImports import *
from datetime import date, datetime
import math
from typing import Any, Optional

import pandas as pd

from allocator import allocate_net_portfolio
from config import PathBConfig, validate_config
from qc_helpers import (
    apply_pretrade_short_gate,
    block_xs_key,
    build_today_mr_bars,
    charge_margin_interest,
    collect_current_weights,
    current_risk_and_xs_gross,
    decompose_sleeve_weights,
    execute_trade_plan,
    log_end_summary,
    log_quarter_status,
    select_xs_universe,
    snapshot_post_state,
    trim_xs_hedge_for_exits,
    update_daily_attribution,
    update_etf_history,
    update_xs_history,
)
from risk import (
    class_vol_ratios,
    equity_vol_ratio,
    ewma_cov,
    portfolio_vol_ratio,
    shrink_to_diag,
)
from sleeve_macro import generate_macro_sleeve
from sleeve_mr import generate_mr_sleeve
from sleeve_xs_equity import generate_xs_equity_sleeve
from types_spec import FundamentalSnapshot, SleeveOutput


class IBKRProTieredFeeModel(FeeModel):
    """IBKR Pro USD Tiered equity fee model ($0.35 min + pass-through, 1% cap)."""

    def get_order_fee(self, parameters: OrderFeeParameters) -> OrderFee:
        qty = float(parameters.order.absolute_quantity)
        price = float(parameters.security.price)
        trade_val = qty * price
        if qty <= 0.0 or trade_val <= 0.0:
            return OrderFee.ZERO
        commission = max(0.35, qty * 0.0035)
        passthrough = max(0.05, qty * 0.0005)
        fee = min(commission + passthrough, trade_val * 0.01)
        return OrderFee(CashAmount(fee, "USD"))


class PathBMultiSleeveAlgorithm(QCAlgorithm):
    """QuantConnect LEAN v2.5 adapter for v4.1 Multi-Asset Reg T Macro + MR."""

    def initialize(self) -> None:
        self.cfg = PathBConfig()
        validate_config(self.cfg)
        self.tickers_by_class = self.cfg.tickers_by_class()

        self.settings.daily_precise_end_time = True
        self.settings.seed_initial_prices = True
        # 0.5% margin floor ($50 margin / $100 notional at 2x leverage on $10k)
        self.settings.minimum_order_margin_portfolio_percentage = 0.005

        self.max_allowed_end_date: Optional[date] = None
        if not self.live_mode:
            start_str = self.cfg.window_c_locked_start if self.cfg.run_window_c else self.cfg.train_start
            end_str = self.cfg.window_c_end if self.cfg.run_window_c else self.cfg.train_end
            start_dt = datetime.strptime(start_str, "%Y-%m-%d")
            end_dt = datetime.strptime(end_str, "%Y-%m-%d")
            self.max_allowed_end_date = end_dt.date()

            self.set_start_date(start_dt.year, start_dt.month, start_dt.day)
            self.set_end_date(end_dt.year, end_dt.month, end_dt.day)
            if self.end_date.date() > self.max_allowed_end_date:
                raise ValueError(
                    f"Backtest end-date violation: {self.end_date.date()} > {self.max_allowed_end_date}"
                )

        # Sets $10,000 for backtests and QC Paper Trading (ignored by live IBKR/Alpaca)
        self.set_cash(self.cfg.starting_cash)
        
        self.set_brokerage_model(
            BrokerageName.INTERACTIVE_BROKERS_BROKERAGE,
            AccountType.MARGIN,
        )
        self.add_security_initializer(self._custom_security_initializer)

        self.etf_set: set[str] = set(self.cfg.all_tickers)
        self.mr_set: set[str] = set(self.cfg.mr_tickers)
        self.xs_hedge_set: set[str] = set(self.cfg.xs_hedge_tickers)
        self.symbols: dict[str, Any] = {}
        self.sym_to_key: dict[Any, str] = {}
        self.key_to_symbol: dict[str, Any] = {}

        if self.cfg.use_macro or self.cfg.use_mr:
            etfs_to_add = self.cfg.all_tickers
        else:
            etfs_to_add = tuple(
                dict.fromkeys([self.cfg.benchmark] + list(self.cfg.xs_hedge_tickers) + [self.cfg.cash_ticker])
            )

        etf_norm = DataNormalizationMode.RAW if self.live_mode else DataNormalizationMode.ADJUSTED
        for ticker in etfs_to_add:
            sec = self.add_equity(ticker, Resolution.MINUTE, data_normalization_mode=etf_norm)
            self._register_symbol(sec.symbol, ticker)

        self.set_benchmark(self.cfg.benchmark)

        self.xs_universe_month: Optional[tuple[int, int]] = None
        self.xs_selected_syms: list[Any] = []
        self.xs_fundamentals: dict[str, FundamentalSnapshot] = {}
        self.xs_active_keys: set[str] = set()
        self.xs_pending_exits: set[str] = set()
        self.xs_blocked_keys: set[str] = set()
        self.xs_px_cache: Optional[pd.DataFrame] = None
        if self.cfg.use_xs:
            self.universe_settings.resolution = Resolution.HOUR
            self.universe_settings.data_normalization_mode = DataNormalizationMode.RAW
            self.universe_settings.schedule.on(self.date_rules.month_start(self.cfg.benchmark))
            self.add_universe(self._select_fundamental)

        self.px_close_cache: Optional[pd.DataFrame] = None
        self.px_high_cache: Optional[pd.DataFrame] = None
        self.intraday_date: Optional[date] = None
        self.intraday_ohlc: dict[str, list[float]] = {}

        self.mr_state_days: dict[str, int] = {}
        self.w_macro_cache: dict[str, float] = {}
        self.w_mr_cache: dict[str, float] = {}
        self.w_xs_cache: dict[str, float] = {}
        self.xs_diag_cache: dict[str, float] = {}
        self.macro_initialized: bool = False
        self.xs_initialized: bool = False
        self.rebalance_macro_flag: bool = True
        self.rebalance_xs_flag: bool = True
        self.last_fast_cut_date: Optional[date] = None

        self.prev_w_macro: dict[str, float] = {}
        self.prev_w_mr: dict[str, float] = {}
        self.prev_w_xs: dict[str, float] = {}
        self.prev_w_bil: float = 0.0
        self.prev_prices: dict[str, float] = {}
        self.dividends_today: dict[str, float] = {}
        self.prev_tpv: float = float(self.cfg.starting_cash)
        self.macro_cum_pnl: float = 0.0
        self.mr_cum_pnl: float = 0.0
        self.xs_cum_pnl: float = 0.0
        self.bil_cum_pnl: float = 0.0
        self.macro_daily_rets: list[float] = []
        self.mr_daily_rets: list[float] = []
        self.xs_daily_rets: list[float] = []
        self.margin_interest_paid: float = 0.0
        self.fast_cuts: int = 0
        self.total_orders: int = 0
        self.invalid_orders: int = 0
        self.canceled_orders: int = 0
        self.order_err_logs: int = 0
        self.max_realized_gross: float = 0.0
        self.lookahead_violations: int = 0
        self.short_cap_events: int = 0
        self.last_logged_quarter: Optional[tuple[int, int]] = None

        self.schedule.on(
            self.date_rules.month_start(self.cfg.benchmark),
            self.time_rules.after_market_open(self.cfg.benchmark, 5),
            self._flag_macro_rebalance,
        )  
        self.schedule.on(
            self.date_rules.every_day(self.cfg.benchmark),
            self.time_rules.before_market_close(self.cfg.benchmark, 10),
            self._rebalance_step,
        )
        self.schedule.on(
            self.date_rules.every_day(self.cfg.benchmark),
            self.time_rules.before_market_close(self.cfg.benchmark, 2),
            self._charge_margin_interest,
        )

    def _register_symbol(self, sym: Any, key: str) -> None:
        self.key_to_symbol[key] = sym
        self.sym_to_key[sym] = key
        self.sym_to_key[str(sym)] = key
        self.sym_to_key[str(sym.id)] = key
        self.sym_to_key[key] = key
        if key in self.etf_set:
            self.symbols[key] = sym
            self.sym_to_key[sym.value] = key

    def _custom_security_initializer(self, security: Any) -> None:
        if self.live_mode:
            security.set_data_normalization_mode(DataNormalizationMode.RAW)
            # Penalize simulated paper fills by 5 bps per side (remove for funded live)
            security.set_slippage_model(ConstantSlippageModel(0.0005))
        else:
            mode = DataNormalizationMode.ADJUSTED if security.symbol.value in self.etf_set else DataNormalizationMode.RAW
            security.set_data_normalization_mode(mode)
            security.set_fee_model(IBKRProTieredFeeModel())
            security.set_margin_interest_rate_model(ShortMarginInterestRateModel())
        security.set_shortable_provider(InteractiveBrokersShortableProvider())
        security.set_leverage(float(self.cfg.leverage))

    def _flag_macro_rebalance(self) -> None:
        self.rebalance_macro_flag = True

    def _select_fundamental(self, fundamental: Any) -> list[Any]:
        cur_ym = (int(self.time.year), int(self.time.month))
        if self.xs_universe_month == cur_ym and self.xs_selected_syms:
            return list(self.xs_selected_syms)

        raw_syms, raw_funds = select_xs_universe(fundamental, self.etf_set, self.cfg)
        new_syms = [s for s in raw_syms if str(s.id) not in self.xs_blocked_keys]
        new_funds = {k: v for k, v in raw_funds.items() if k not in self.xs_blocked_keys}
        for sym in new_syms:
            self._register_symbol(sym, str(sym.id))

        self.xs_universe_month = cur_ym
        self.xs_selected_syms = new_syms
        self.xs_fundamentals = new_funds
        self.rebalance_xs_flag = True
        return list(new_syms)

    def on_securities_changed(self, changes: Any) -> None:
        for sec in changes.added_securities:
            sym = sec.symbol
            if sym.value in self.etf_set:
                continue
            key = str(sym.id)
            if key in self.xs_blocked_keys:
                continue
            self._register_symbol(sym, key)
            self.xs_active_keys.add(key)
            self.xs_pending_exits.discard(key)

        for sec in changes.removed_securities:
            sym = sec.symbol
            if sym.value in self.etf_set:
                continue
            key = str(sym.id)
            self.xs_active_keys.discard(key)
            self.xs_fundamentals.pop(key, None)
            self.w_xs_cache.pop(key, None)
            if self.portfolio[sym].invested and key not in self.xs_blocked_keys:
                self.xs_pending_exits.add(key)
        trim_xs_hedge_for_exits(self)

    def on_data(self, data: Slice) -> None:
        cur_date = self.time.date()
        if self.intraday_date != cur_date:
            self.intraday_date = cur_date
            self.intraday_ohlc = {}
            self.dividends_today = {}

        if self.cfg.use_xs:
            if data.delistings is not None and len(data.delistings) > 0:
                for sym, dl in data.delistings.items():
                    if dl.type == DelistingType.WARNING and self.portfolio[sym].invested:
                        key = str(sym.id)
                        if key not in self.xs_blocked_keys:
                            self.xs_pending_exits.add(key)
                        self.w_xs_cache.pop(key, None)
                trim_xs_hedge_for_exits(self)
            if data.splits is not None and len(data.splits) > 0:
                for sym, split in data.splits.items():
                    if split.type == SplitType.SPLIT_OCCURRED:
                        key = str(sym.id)
                        if key in self.prev_prices:
                            sf = float(split.split_factor)
                            if math.isfinite(sf) and sf > 0.0:
                                self.prev_prices[key] *= sf
            if data.dividends is not None and len(data.dividends) > 0:
                for sym, div in data.dividends.items():
                    key = str(sym.id)
                    dist = float(div.distribution)
                    if math.isfinite(dist) and dist > 0.0:
                        self.dividends_today[key] = self.dividends_today.get(key, 0.0) + dist

        if not self.cfg.use_mr:
            return
        bars = data.bars
        for ticker in self.cfg.mr_tickers:
            sym = self.symbols[ticker]
            if sym not in bars:
                continue
            bar = bars[sym]
            o_px, h_px, l_px, c_px = float(bar.open), float(bar.high), float(bar.low), float(bar.close)
            if not (
                math.isfinite(o_px)
                and math.isfinite(h_px)
                and math.isfinite(l_px)
                and math.isfinite(c_px)
                and c_px > 0.0
                and h_px >= l_px
            ):
                continue
            if ticker not in self.intraday_ohlc:
                self.intraday_ohlc[ticker] = [o_px, h_px, l_px, c_px]
            else:
                rec = self.intraday_ohlc[ticker]
                if h_px > rec[1]:
                    rec[1] = h_px
                if l_px < rec[2]:
                    rec[2] = l_px
                rec[3] = c_px

    def _apply_all_asset_fast_brake(
        self,
        today: date,
        px_daily: pd.DataFrame,
        cov_fast: pd.DataFrame,
        cov_slow: pd.DataFrame,
    ) -> bool:
        """Monotonically de-risk spiking classes or Macro book with cooldown and floor."""
        if not self.w_macro_cache or cov_fast.empty or cov_slow.empty:
            return False

        cooldown = int(self.cfg.fast_derisk_cooldown_days)
        if (
            cooldown > 0
            and self.last_fast_cut_date is not None
            and (today - self.last_fast_cut_date).days < cooldown
        ):
            return False

        cls_vrs = class_vol_ratios(
            cov_fast, cov_slow, self.tickers_by_class, vol_floor=float(self.cfg.vol_floor)
        )
        port_vr = portfolio_vol_ratio(
            self.w_macro_cache,
            cov_fast,
            cov_slow,
            tickers=self.cfg.macro_tickers,
            min_diag=float(self.cfg.cov_min_diag),
            vol_floor=float(self.cfg.vol_floor),
        )
        cls_thresh = float(self.cfg.fast_derisk_vol_ratio)
        port_thresh = float(self.cfg.portfolio_fast_derisk_ratio)

        spiking_classes: list[str] = []
        for cls_name, vr in cls_vrs.items():
            if vr > cls_thresh:
                cls_gross = sum(
                    abs(float(self.w_macro_cache.get(t, 0.0)))
                    for t in self.tickers_by_class[cls_name]
                )
                if cls_gross > 0.10:
                    spiking_classes.append(cls_name)

        old_gross = sum(abs(float(self.w_macro_cache.get(t, 0.0))) for t in self.cfg.macro_tickers)
        port_spike = port_vr > port_thresh and old_gross > 0.20
        if not spiking_classes and not port_spike:
            return False

        trimmed = dict(self.w_macro_cache)
        if spiking_classes:
            macro_fast = generate_macro_sleeve(px_daily, cov_fast, cov_slow, self.cfg)
            for cls_name in spiking_classes:
                for t in self.tickers_by_class[cls_name]:
                    w_old = float(trimmed.get(t, 0.0))
                    if abs(w_old) <= 1e-9:
                        continue
                    w_cand = float(macro_fast.weights.get(t, 0.0))
                    if w_old > 0.0:
                        trimmed[t] = min(w_old, max(0.0, w_cand))
                    else:
                        trimmed[t] = max(w_old, min(0.0, w_cand))

        if port_spike:
            min_scale = float(self.cfg.fast_derisk_min_scale)
            brake = max(min_scale, min(1.0, 1.0 / port_vr))
            for t in self.cfg.macro_tickers:
                w_old = float(self.w_macro_cache.get(t, 0.0))
                w_cur = float(trimmed.get(t, 0.0))
                if abs(w_cur) > 1e-9:
                    cap_abs = min(abs(w_cur), abs(w_old) * brake)
                    trimmed[t] = math.copysign(cap_abs, w_cur)

        new_gross = sum(abs(float(trimmed.get(t, 0.0))) for t in self.cfg.macro_tickers)
        if (old_gross - new_gross) > float(self.cfg.band):
            self.w_macro_cache = trimmed
            self.last_fast_cut_date = today
            self.fast_cuts += 1
            cls_tag = (
                ",".join(f"{c}:{cls_vrs[c]:.2f}" for c in spiking_classes)
                if spiking_classes
                else "PORT"
            )
            self.log(
                f"FAST_CUT {today} PortVR={port_vr:.2f} Spikes={cls_tag} "
                f"MacroG={old_gross:.2f}->{new_gross:.2f}"
            )
            return True
        return False

    def _rebalance_step(self) -> None:
        today = self.time.date()
        if (not self.live_mode) and self.max_allowed_end_date is not None and today > self.max_allowed_end_date:
            raise ValueError(f"Backtest end-date violation: {today} > {self.max_allowed_end_date}")

        stale_xs_canceled = False
        for open_ord in self.transactions.get_open_orders():
            if open_ord.time.date() < today:
                self.transactions.cancel_order(open_ord.id)
                sym = open_ord.symbol
                if self.cfg.use_xs and sym.value not in self.etf_set and block_xs_key(self, str(sym.id)):
                    stale_xs_canceled = True

        tpv = float(self.portfolio.total_portfolio_value)
        if tpv <= 0.0 or not math.isfinite(tpv):
            return

        update_daily_attribution(self)

        do_macro = self.cfg.use_macro and (self.rebalance_macro_flag or not self.macro_initialized)
        do_xs = self.cfg.use_xs and (
            (self.rebalance_xs_flag or not self.xs_initialized)
            and len(self.xs_fundamentals) >= int(self.cfg.xs_long_count)
        )
        need_daily_etf = self.cfg.use_macro or self.cfg.use_mr

        drift_limit = (
            float(self.cfg.xs_max_gross) + 0.08
            if (self.cfg.use_xs and not self.cfg.use_macro and not self.cfg.use_mr)
            else min(float(self.cfg.max_gross) + 0.07, float(self.cfg.leverage) - 0.08)
        )
        has_cached = bool(self.w_xs_cache or self.w_macro_cache or self.w_mr_cache)
        realized_gross_now, realized_xs_gross_now = current_risk_and_xs_gross(self, tpv)
        drift_breach = has_cached and math.isfinite(realized_gross_now) and realized_gross_now > drift_limit
        xs_drift_breach = (
            self.cfg.use_xs
            and bool(self.w_xs_cache)
            and math.isfinite(realized_xs_gross_now)
            and realized_xs_gross_now > (float(self.cfg.xs_max_gross) + 0.08)
        )

        if not (do_macro or do_xs or need_daily_etf or self.xs_pending_exits or stale_xs_canceled or drift_breach or xs_drift_breach):
            snapshot_post_state(self, tpv)
            return

        liquidated_now: set[str] = set()
        if self.xs_pending_exits:
            remaining: set[str] = set()
            for key in list(self.xs_pending_exits):
                if key in self.xs_blocked_keys:
                    continue
                sym = self.key_to_symbol.get(key)
                if sym is None or not self.portfolio[sym].invested:
                    continue
                if sym in self.securities and (not self.securities[sym].is_tradable):
                    self.w_xs_cache.pop(key, None)
                    continue
                if self.is_market_open(sym):
                    self.liquidate(sym)
                    self.prev_w_xs.pop(key, None)
                    self.w_xs_cache.pop(key, None)
                    liquidated_now.add(key)
                else:
                    remaining.add(key)
            self.xs_pending_exits = remaining
            if liquidated_now:
                trim_xs_hedge_for_exits(self)

        if not (do_macro or do_xs or need_daily_etf or liquidated_now or stale_xs_canceled or drift_breach or xs_drift_breach):
            snapshot_post_state(self, tpv)
            return

        px_daily = pd.DataFrame(dtype=float)
        prev_highs: dict[str, float] = {}
        if do_xs or need_daily_etf:
            px_daily, prev_highs = update_etf_history(self, today)
            if px_daily.empty and not (liquidated_now or stale_xs_canceled or drift_breach):
                snapshot_post_state(self, tpv)
                return

        cov_fast = pd.DataFrame(dtype=float)
        cov_slow = pd.DataFrame(dtype=float)
        eq_vol_ratio_val = 1.0
        if need_daily_etf and not px_daily.empty:
            rets = px_daily.pct_change().dropna(how="all")
            cov_fast = shrink_to_diag(
                ewma_cov(rets, self.cfg.ewma_fast_span, self.cfg.ewma_min_periods, True, self.cfg.trading_days_per_year, self.cfg.cov_min_diag),
                self.cfg.cov_shrinkage,
                self.cfg.cov_min_diag,
            )
            cov_slow = shrink_to_diag(
                ewma_cov(rets, self.cfg.ewma_slow_span, self.cfg.ewma_min_periods, True, self.cfg.trading_days_per_year, self.cfg.cov_min_diag),
                self.cfg.cov_shrinkage,
                self.cfg.cov_min_diag,
            )
            eq_vol_ratio_val = equity_vol_ratio(
                cov_fast,
                cov_slow,
                equity_tickers=self.cfg.equity_tickers,
                vol_floor=float(self.cfg.vol_floor),
            )

        active_sleeves: list[SleeveOutput] = []
        force_rebalance = bool(drift_breach)
        if self.cfg.use_macro:
            if do_macro:
                macro_out = generate_macro_sleeve(px_daily, cov_fast, cov_slow, self.cfg)
                self.w_macro_cache = dict(macro_out.weights)
                self.macro_initialized = True
                self.rebalance_macro_flag = False
                eq_vol_ratio_val = float(macro_out.diagnostics.get("eq_vol_ratio", eq_vol_ratio_val))
            elif self._apply_all_asset_fast_brake(today, px_daily, cov_fast, cov_slow):
                force_rebalance = True

            active_sleeves.append(
                SleeveOutput("macro", dict(self.w_macro_cache), float(self.cfg.macro_target_vol), {"eq_vol_ratio": eq_vol_ratio_val})
            )

        prev_mr_weights = dict(self.w_mr_cache)
        if self.cfg.use_mr:
            today_bars = build_today_mr_bars(self, today, self.intraday_date, self.intraday_ohlc)
            mr_out, self.mr_state_days = generate_mr_sleeve(
                px_daily, today_bars, eq_vol_ratio_val, self.mr_state_days, self.cfg, prev_highs=prev_highs
            )
            self.w_mr_cache = dict(mr_out.weights)
            active_sleeves.append(mr_out)

        xs_rebalanced = False
        if self.cfg.use_xs:
            if do_xs and self.cfg.benchmark in px_daily.columns:
                xs_px = update_xs_history(self, today)
                if not xs_px.empty:
                    held_xs_keys = {k for k in self.w_xs_cache if k not in self.xs_hedge_set}
                    clean_funds = {k: v for k, v in self.xs_fundamentals.items() if k not in self.xs_blocked_keys}
                    tech_ticker = self.cfg.xs_tech_hedge_ticker
                    qqq_daily = px_daily[tech_ticker] if tech_ticker in px_daily.columns else None
                    xs_out = generate_xs_equity_sleeve(
                        xs_px, px_daily[self.cfg.benchmark], clean_funds, held_xs_keys, self.cfg, qqq_daily=qqq_daily
                    )
                    if xs_out.weights:
                        self.w_xs_cache = dict(xs_out.weights)
                        self.xs_diag_cache = dict(xs_out.diagnostics)
                        self.xs_initialized = True
                        self.rebalance_xs_flag = False
                        xs_rebalanced = True
            if self.w_xs_cache:
                active_sleeves.append(
                    SleeveOutput("xs_equity", dict(self.w_xs_cache), float(self.cfg.xs_target_vol), dict(self.xs_diag_cache))
                )

        current_weights = collect_current_weights(self, tpv, liquidated_now)
        final_targets, alloc_diag = allocate_net_portfolio(
            active_sleeves,
            cov_slow,
            current_weights,
            self.cfg,
            prev_mr_weights=prev_mr_weights,
            force_rebalance=force_rebalance,
            sync_xs_hedges=bool(xs_rebalanced or liquidated_now or stale_xs_canceled or xs_drift_breach),
            allow_xs_rebalance=bool(xs_rebalanced or xs_drift_breach),
        )
        self.short_cap_events += apply_pretrade_short_gate(self, final_targets, current_weights, tpv)

        executed_weights = execute_trade_plan(
            self, final_targets, current_weights, tpv, liquidated_now, drift_breach, xs_drift_breach
        )
        self.prev_w_macro, self.prev_w_mr, self.prev_w_xs = decompose_sleeve_weights(
            executed_weights,
            self.w_macro_cache,
            self.w_mr_cache,
            self.w_xs_cache,
            self.etf_set,
            float(alloc_diag.get("etf_vol_scale", 1.0)),
            float(alloc_diag.get("vol_scale", 1.0)),
            self.cfg,
        )
        self.prev_w_bil = float(executed_weights.get(self.cfg.cash_ticker, 0.0))
        snapshot_post_state(self, tpv)
        log_quarter_status(self, tpv, alloc_diag, final_targets)

    def _charge_margin_interest(self) -> None:
        charge_margin_interest(self)

    def on_order_event(self, order_event: Any) -> None:
        if order_event.status == OrderStatus.SUBMITTED:
            self.total_orders += 1
            return

        if order_event.status == OrderStatus.FILLED:
            if self.live_mode:
                self.notify.email(
                    "anchoviemind@gmail.com",
                    f"PathB Fill: {order_event.symbol.value}",
                    f"{self.time} | {order_event.symbol.value} qty={order_event.fill_quantity} @ ${order_event.fill_price:.2f}",
                )
            return

        if order_event.status not in (OrderStatus.INVALID, OrderStatus.CANCELED):
            return

        if order_event.status == OrderStatus.INVALID:
            self.invalid_orders += 1
            status_label = "INVALID"
        else:
            self.canceled_orders += 1
            status_label = "CANCELED"

        sym = order_event.symbol
        if self.cfg.use_xs and sym.value not in self.etf_set:
            is_untradable = sym in self.securities and (not self.securities[sym].is_tradable)
            if order_event.status == OrderStatus.CANCELED or is_untradable:
                block_xs_key(self, str(sym.id))

        if self.live_mode:
            self.notify.email(
                "anchoviemind@gmail.com",
                f"PathB Order {status_label}: {sym.value}",
                f"{self.time} | {status_label} {sym.value} qty={order_event.quantity} | {order_event.message}",
            )

        if self.order_err_logs < 10:
            self.order_err_logs += 1
            self.log(f"ORD_ERR {self.time.date()} {status_label} {sym} qty={order_event.quantity} {order_event.message}")

    def on_end_of_algorithm(self) -> None:
        log_end_summary(self)