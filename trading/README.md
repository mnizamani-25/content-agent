# ETF dip-buy trading bot

Separate from the video pipeline. Research and a daily paper-trading report for a small
($75) Robinhood account.

## Rules
- **Buy** an ETF from `engine.UNIVERSE` when its 2-day RSI is below 10, it closed above its 50- and
  200-day averages, and SPY closed above its 50-day average. Fill at the next open.
- **Sell** when the 2-day RSI goes above 70, or after 10 trading days. Fill at the next open.
- At most 3 positions, each about a third of the account.

Robinhood screener: "Bot - ETF Dip Buy (RSI2)" covers the buy rule except the SPY filter.

Later studies, neither live: `research/daily/` (ETFs without the SPY filter) and `research/stocks/` (single-stock screener and rules).

## Backtests (`research/`, daily bars from Robinhood, 2022-01 to 2026-12, $75 start)
| | win rate | result | worst drop |
|---|---|---|---|
| these rules | 67% | $94 (+25%) | -8% |
| SPY buy and hold | - | $115 (+53%) | about -25% |

- Re-tuning every 6 months did not reliably beat these fixed rules.
- The same rules made money on Bitcoin funds (69% wins), and lost money on currency funds.
- The small-cap breakout strategy lost money over 5 years (-45%) and was dropped.

## Daily report
```
python -m trading.daily --bars <get_equity_historicals JSON for engine.UNIVERSE>
```
The paper account is rebuilt each run from `daily.START` ($75), so no state is stored.
Ask for bars from about 15 months before today, so the 200-day average is filled in.

## Live trading safeguards (`review.py`, `config.json`)
Rebuilt each run from the account's filled orders since `live_start`.
- **Automatic stop:** when the strategy's P&L falls 15% (`halt_drawdown`) from its peak, measured against
  the money in the account, new buys stop; sells continue. To resume, set `halt_reset_date` to the
  resume date.
- **Add-money rule:** in the last 14 days, at least 3 closed trades, at least 60% won, a profit, and less
  than a 5% drawdown. The weekly summary then suggests a $25 deposit. It never moves money.
- **Weekly summary:** `python -m trading.review ... --weekly` adds what the rules did on paper since
  `live_start`, and the dollar-filter version (UUP below its 50-day average), which is watched but not traded.
