# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, List, Dict
import json
import numpy as np

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=series.index).rolling(window=period, min_periods=period).mean()
    avg_loss = pd.Series(loss, index=series.index).rolling(window=period, min_periods=period).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out.fillna(method="bfill").fillna(50.0)

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = (df['high'] - df['low']).abs()
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()

def swing_points(df: pd.DataFrame, left: int = 2, right: int = 2) -> pd.DataFrame:
    highs = df['high'].values
    lows = df['low'].values
    n = len(df)
    swing_high = np.zeros(n, dtype=bool)
    swing_low = np.zeros(n, dtype=bool)
    for i in range(left, n - right):
        if highs[i] == max(highs[i - left:i + right + 1]):
            swing_high[i] = True
        if lows[i] == min(lows[i - left:i + right + 1]):
            swing_low[i] = True
    out = pd.DataFrame({'swing_high': swing_high, 'swing_low': swing_low}, index=df.index)
    return out

def recent_structure_trend(df_h4: pd.DataFrame, lookback_swings: int = 6) -> pd.Series:
    sp = swing_points(df_h4, left=2, right=2)
    highs_idx = list(sp.index[sp['swing_high']])
    lows_idx = list(sp.index[sp['swing_low']])
    trend = pd.Series(index=df_h4.index, dtype="object")
    hh_points = []
    ll_points = []

    for i, ts in enumerate(df_h4.index):
        sh_mask = (sp.index <= ts) & sp['swing_high']
        sl_mask = (sp.index <= ts) & sp['swing_low']
        sh_idx = list(sp.index[sh_mask])[-lookback_swings:]
        sl_idx = list(sp.index[sl_mask])[-lookback_swings:]
        hh_points = [(t, df_h4.loc[t, 'high']) for t in sh_idx]
        ll_points = [(t, df_h4.loc[t, 'low']) for t in sl_idx]

        def is_up(points_high, points_low) -> bool:
            if len(points_high) < 2 or len(points_low) < 2:
                return False
            hh = points_high[-1][1] > points_high[-2][1]
            hl = points_low[-1][1] > points_low[-2][1]
            return hh and hl

        def is_down(points_high, points_low) -> bool:
            if len(points_high) < 2 or len(points_low) < 2:
                return False
            lh = points_high[-1][1] < points_high[-2][1]
            ll = points_low[-1][1] < points_low[-2][1]
            return lh and ll

        if is_up(hh_points, ll_points):
            trend.iloc[i] = 'up'
        elif is_down(hh_points, ll_points):
            trend.iloc[i] = 'down'
        else:
            trend.iloc[i] = 'na'

    return trend

def nearest_sr(price: float, swing_levels: list, tolerance: float):
    if not swing_levels:
        return None
    distances = [abs(price - lvl) for lvl in swing_levels]
    min_idx = int(np.argmin(distances))
    if distances[min_idx] <= tolerance:
        return swing_levels[min_idx]
    return None

from dataclasses import dataclass

@dataclass
class PropFirmRules:
    profit_target_pct: float = 10.0             # target e.g. +10%
    max_daily_dd_pct: float = 5.0               # e.g. -5%
    max_total_dd_pct: float = 10.0              # e.g. -10%
    min_trading_days: int = 5                   # minimum number of distinct trading days
    leverage: float = 30.0                      # informational
    risk_per_trade_pct: float = 0.75            # <=1% recommended
    reduce_size_on_dd: bool = True              # reduce risk to half after any drawdown until new HWM
    drawdown_policy: DrawdownPolicy = DrawdownPolicy()


@dataclass
class BacktestConfig:
    starting_balance: float = 100_000.0
    instrument: str = "XAUUSD"
    point_value: float = 1.0
    tick_size: float = 0.01
    sr_tolerance_ticks: int = 5
    rsi_period: int = 14
    ma_period: int = 20
    atr_period: int = 14
    rr_min: float = 2.0
    sl_buffer_atr: float = 0.1

# ---------------------------
# Drawdown Policy (Static vs Trailing, Equity vs Balance)
# ---------------------------

@dataclass
class DrawdownPolicy:
    # Total drawdown can be anchored to initial balance (static) or to high-water mark (trailing).
    total_mode: str = "static"        # "static" | "trailing"
    # Basis used for total drawdown checks: realized balance only, or equity (incl unrealized).
    basis: str = "equity"             # "balance" | "equity"
    # Daily DD basis: often equity-based. Keep separate because some firms mix rules.
    daily_basis: str = "equity"       # "balance" | "equity"
    # Whether to use a conservative intrabar worst-case estimate when a trade is open.
    intrabar_worst_case: bool = True

    def total_dd_base(self, starting_balance: float, high_water_mark: float) -> float:
        return high_water_mark if self.total_mode == "trailing" else starting_balance

    def breach_level(self, base: float, dd_pct: float) -> float:
        return base * (1.0 - dd_pct / 100.0)


def unrealized_pnl_worst_case(trade, bar_high: float, bar_low: float) -> float:
    """Conservative worst-case unrealized PnL within the bar for an open trade."""
    if trade is None:
        return 0.0
    sign = 1 if trade.direction == 'long' else -1
    adverse = bar_low if trade.direction == 'long' else bar_high
    return (adverse - trade.entry) * sign * trade.size


def unrealized_pnl_mark_to_close(trade, bar_close: float) -> float:
    if trade is None:
        return 0.0
    sign = 1 if trade.direction == 'long' else -1
    return (bar_close - trade.entry) * sign * trade.size

@dataclass
class Trade:
    entry_time: pd.Timestamp
    direction: str
    entry: float
    sl: float
    tp: float
    risk_amt: float
    size: float
    exit_time: object = None
    exit_price: float = None
    pnl: float = None

def is_bullish_engulfing(df: pd.DataFrame, i: int) -> bool:
    if i < 1: return False
    prev = df.iloc[i-1]; cur = df.iloc[i]
    return (cur['close'] > cur['open']) and (prev['close'] < prev['open']) and (cur['close'] >= prev['open']) and (cur['open'] <= prev['close'])

def is_bearish_engulfing(df: pd.DataFrame, i: int) -> bool:
    if i < 1: return False
    prev = df.iloc[i-1]; cur = df.iloc[i]
    return (cur['close'] < cur['open']) and (prev['close'] > prev['open']) and (cur['close'] <= prev['open']) and (cur['open'] >= prev['close'])

def is_pinbar(df: pd.DataFrame, i: int, tail_ratio: float = 2.0):
    cur = df.iloc[i]
    body = abs(cur['close'] - cur['open'])
    upper = cur['high'] - max(cur['close'], cur['open'])
    lower = min(cur['close'], cur['open']) - cur['low']
    avg_range = (df['high'] - df['low']).rolling(20).mean().iloc[i]
    if avg_range == 0 or pd.isna(avg_range):
        return False, None
    if lower > tail_ratio * body and (cur['high'] - cur['low']) >= 0.8 * avg_range:
        return True, 'bull'
    if upper > tail_ratio * body and (cur['high'] - cur['low']) >= 0.8 * avg_range:
        return True, 'bear'
    return False, None

def is_inside_bar(df: pd.DataFrame, i: int) -> bool:
    if i < 1: return False
    prev = df.iloc[i-1]; cur = df.iloc[i]
    return (cur['high'] <= prev['high']) and (cur['low'] >= prev['low'])

class PropFirmStrategyEngine:
    def __init__(self, rules: PropFirmRules, cfg: BacktestConfig):
        self.rules = rules; self.cfg = cfg

    def backtest(self, df: pd.DataFrame, tz: str = None):
        data = df.copy()
        data['datetime'] = pd.to_datetime(data['datetime'], utc=True)
        if tz: data['datetime'] = data['datetime'].dt.tz_convert(tz)
        data = data.set_index('datetime').sort_index()

        h1 = data.resample('1H').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
        h4 = data.resample('4H').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()

        h1['rsi'] = rsi(h1['close'], period=self.cfg.rsi_period)
        h1['ma'] = sma(h1['close'], period=self.cfg.ma_period)
        h1['atr'] = atr(h1, period=self.cfg.atr_period).fillna(method='bfill')
        h4['ma'] = sma(h4['close'], period=self.cfg.ma_period)
        h4_trend = recent_structure_trend(h4, lookback_swings=6)
        h4['trend'] = h4_trend
        h1['trend'] = h4['trend'].reindex(h1.index, method='ffill').fillna('na')

        sp_h1 = swing_points(h1, left=2, right=2)
        h1['swing_high'] = sp_h1['swing_high']; h1['swing_low'] = sp_h1['swing_low']
        swing_high_levels = []; swing_low_levels = []

        equity = self.cfg.starting_balance; hwm = equity
        day_open_equity = {}; min_trading_days_set = set()
        open_trades = []; closed_trades = []
        risk_per_trade_pct_dynamic = self.rules.risk_per_trade_pct

        def day_key(ts):
            return pd.Timestamp(year=ts.year, month=ts.month, day=ts.day, tz=ts.tz)

        idx_list = list(h1.index)
        for i in range(len(idx_list)):
            ts = idx_list[i]; row = h1.iloc[i]
            dkey = day_key(ts)
            if dkey not in day_open_equity:
                day_open_equity[dkey] = equity

            if bool(row['swing_high']):
                swing_high_levels.append(row['high']); swing_high_levels = swing_high_levels[-200:]
            if bool(row['swing_low']):
                swing_low_levels.append(row['low']); swing_low_levels = swing_low_levels[-200:]

            if open_trades:
                tr = open_trades[0]
                bar_high = row['high']; bar_low = row['low']
                exit = None
                if tr.direction == 'long':
                    if bar_low <= tr.sl: exit = (ts, tr.sl)
                    elif bar_high >= tr.tp: exit = (ts, tr.tp)
                else:
                    if bar_high >= tr.sl: exit = (ts, tr.sl)
                    elif bar_low <= tr.tp: exit = (ts, tr.tp)
                if exit:
                    tr.exit_time, tr.exit_price = exit
                    sign = 1 if tr.direction == 'long' else -1
                    tr.pnl = (tr.exit_price - tr.entry) * sign * tr.size
                    equity += tr.pnl
                    open_trades.clear(); closed_trades.append(tr)
                    if equity > hwm:
                        hwm = equity
                        if self.rules.reduce_size_on_dd:
                            risk_per_trade_pct_dynamic = self.rules.risk_per_trade_pct
                    else:
                        if self.rules.reduce_size_on_dd:
                            risk_per_trade_pct_dynamic = max(self.rules.risk_per_trade_pct * 0.5, 0.1)
                    day_open = day_open_equity[dkey]
                    daily_check_value = equity
                    day_dd = 100.0 * (daily_check_value - day_open) / day_open
                    if day_dd <= -self.rules.max_daily_dd_pct:
                        pass

            target_equity = self.cfg.starting_balance * (1 + self.rules.profit_target_pct / 100.0)
            if equity >= target_equity: continue

            dd_base = hwm if self.rules.trailing else self.cfg.starting_balance
            if equity <= dd_base * (1 - self.rules.max_total_dd_pct / 100.0): break

            day_dd_now = 100.0 * (equity - day_open_equity[dkey]) / day_open_equity[dkey]
            if day_dd_now <= -self.rules.max_daily_dd_pct: continue
            if open_trades: continue

            trend = row['trend']
            if trend not in ('up', 'down'): continue

            rsi_val = row['rsi']; ma_val = row['ma']; price = row['close']; cur_atr = max(row['atr'], 1e-9)
            tolerance = self.cfg.tick_size * 5

            if trend == 'up':
                near_level = nearest_sr(price, swing_low_levels, tolerance); cond_rsi = (rsi_val <= 30.0)
            else:
                near_level = nearest_sr(price, swing_high_levels, tolerance); cond_rsi = (rsi_val >= 70.0)
            if near_level is None or not cond_rsi: continue

            if i < 1: continue
            prev = h1.iloc[i-1]
            crossed = ((price > ma_val) and (prev['close'] <= prev['ma'])) if trend == 'up' else ((price < ma_val) and (prev['close'] >= prev['ma']))

            def is_bullish_engulfing_local(df, i):
                if i < 1: return False
                prev = df.iloc[i-1]; cur = df.iloc[i]
                return (cur['close'] > cur['open']) and (prev['close'] < prev['open']) and (cur['close'] >= prev['open']) and (cur['open'] <= prev['close'])

            def is_bearish_engulfing_local(df, i):
                if i < 1: return False
                prev = df.iloc[i-1]; cur = df.iloc[i]
                return (cur['close'] < cur['open']) and (prev['close'] > prev['open']) and (cur['close'] <= prev['open']) and (cur['open'] >= prev['close'])

            bull_eng = is_bullish_engulfing_local(h1, i)
            bear_eng = is_bearish_engulfing_local(h1, i)
            # minimalistic pinbar surrogate omitted in compact lib

            pattern_ok = False
            if trend == 'up':
                breakout = price > prev['high']
                pattern_ok = bull_eng or breakout
            else:
                breakout = price < prev['low']
                pattern_ok = bear_eng or breakout

            if not (pattern_ok and crossed): continue

            direction = 'long' if trend == 'up' else 'short'
            entry = price
            if direction == 'long':
                sl = min(near_level, row['low']) - 0.1 * cur_atr
                risk_per_unit = entry - sl
            else:
                sl = max(near_level, row['high']) + 0.1 * cur_atr
                risk_per_unit = sl - entry
            if risk_per_unit <= 0: continue

            tp = entry + 2.0 * risk_per_unit if direction == 'long' else entry - 2.0 * risk_per_unit

            risk_amt = equity * (risk_per_trade_pct_dynamic / 100.0)
            size = risk_amt / risk_per_unit
            if not np.isfinite(size) or size <= 0: continue

            open_trades.append(type('T', (), {
                'entry_time': ts, 'direction': direction, 'entry': entry, 'sl': sl, 'tp': tp,
                'risk_amt': risk_amt, 'size': size, 'exit_time': None, 'exit_price': None, 'pnl': None
            }))
            min_trading_days_set.add(pd.Timestamp(year=ts.year, month=ts.month, day=ts.day, tz=ts.tz))

        result = {
            "starting_balance": self.cfg.starting_balance,
            "ending_balance": equity,
            "hwm": hwm,
            "profit_target_pct": self.rules.profit_target_pct,
            "passed_target": equity >= self.cfg.starting_balance * (1 + self.rules.profit_target_pct/100.0),
            "min_trading_days_required": self.rules.min_trading_days,
            "min_trading_days_met": len(min_trading_days_set) >= self.rules.min_trading_days,
            "total_trades": len(closed_trades),
            "win_rate": float(np.mean([1.0 if getattr(t,'pnl',0) and t.pnl > 0 else 0.0 for t in closed_trades])) if closed_trades else 0.0,
        }
        trade_log = []
        for t in closed_trades:
            trade_log.append({
                "entry_time": str(t.entry_time), "dir": t.direction, "entry": t.entry,
                "sl": t.sl, "tp": t.tp, "exit_time": str(t.exit_time) if t.exit_time else None,
                "exit_price": t.exit_price, "pnl": t.pnl
            })
        return {"summary": result, "trades": trade_log}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to OHLCV CSV with columns: datetime,open,high,low,close,volume")
    parser.add_argument("--tz", default=None, help="IANA timezone, e.g., Europe/Copenhagen")
    parser.add_argument("--json_out", default=None, help="Path to write JSON results")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    rules = PropFirmRules()
    cfg = BacktestConfig()
    engine = PropFirmStrategyEngine(rules, cfg)
    res = engine.backtest(df, tz=args.tz)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res["summary"], indent=2))
