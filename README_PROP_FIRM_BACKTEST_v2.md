# Prop Firm Challenge Strategy — Faithful Backtest (H4 Trend / H1 RSI+MA+S/R)

This scaffold codifies the exact execution you specified:

1) Identify **trend structure on H4** (higher-high/higher-low = up; lower-high/lower-low = down).
2) On H1, compute **20 SMA** and **RSI(14)**.
3) **RSI extreme** on H1 (>=70 for shorts, <=30 for longs) **AND** price touches **support/resistance** (recent fractal swings).
4) **Candlestick confirmation OR breakout** in trend direction **AND** a **cross of the 20 SMA**.
5) **Stop** beyond the S/R (with small ATR buffer). **Take Profit** at **≥2R**.
6) **Prop firm constraints** enforced: profit target, max daily DD, total (trailing) DD, min trading days, risk-per-trade, size reduction after drawdown.

## Input Data
- CSV with columns: `datetime,open,high,low,close,volume` (ISO datetimes). Any base timeframe ≥ 1h; the script resamples to H1/H4.

## Quick Start (as a script)
```bash
python prop_firm_backtester_v2.py --csv path/to/ohlcv.csv --tz Europe/Copenhagen --json_out results.json
```

## Programmatic Use
```python
import pandas as pd
from prop_firm_backtester import PropFirmRules, BacktestConfig, PropFirmStrategyEngine

df = pd.read_csv("path/to/ohlcv.csv")
rules = PropFirmRules(profit_target_pct=10.0, max_daily_dd_pct=5.0, max_total_dd_pct=10.0, trailing=True,
                      min_trading_days=5, risk_per_trade_pct=0.75, reduce_size_on_dd=True)
cfg = BacktestConfig(starting_balance=100_000.0)
engine = PropFirmStrategyEngine(rules, cfg)
res = engine.backtest(df, tz="Europe/Copenhagen")
print(res["summary"])
```

## Notes & Extension Points
- **Trend structure**: uses fractal swing highs/lows on H4 to infer HH/HL or LH/LL.
- **Support/Resistance**: most recent H1 fractal swings; touch tolerance is configurable.
- **Patterns**: engulfing, pinbar (long/short), inside bar, or simple breakout of prior H1 bar.
- **Stops/Targets**: SL at S/R ± ATR buffer; TP fixed at 2R (configurable).
- **Risk**: risk-per-trade defaults to 0.75%; halves after any equity drawdown until a new HWM.
- **Constraints**: max daily DD (default 5%), max total DD (10%) with **trailing** off equity HWM, min 5 trading days.

## CSV Schema Example
```csv
datetime,open,high,low,close,volume
2024-01-01T00:00:00Z,2050.0,2052.5,2047.0,2051.0,1234
2024-01-01T01:00:00Z,2051.0,2055.0,2049.0,2054.0,1432
...
```

## Limitations
- No slippage/commission modeled (add easily where positions are sized).
- One position at a time to keep prop-firm risk tight.
- If your prop firm defines **daily DD** off **equity vs balance**, adjust the daily open equity logic accordingly.

## Where to edit
- Tuning thresholds: `BacktestConfig` (e.g., `sr_tolerance_ticks`, `sl_buffer_atr`, `rr_min`).
- Candlestick filters: see helper functions in the library.
- Risk policy: `PropFirmRules` (risk %, min trading days, trailing vs absolute DD).


## DrawdownPolicy
This version supports configurable drawdown semantics:
- Total drawdown: `static` (anchored to start balance) or `trailing` (anchored to high-water mark)
- Basis: `balance` (realized) or `equity` (includes unrealized)
- Daily basis can be set independently
- Optional intrabar worst-case (conservative) when a trade is open

In code: set `rules.drawdown_policy = DrawdownPolicy(total_mode='trailing', basis='equity', daily_basis='equity', intrabar_worst_case=True)`.
