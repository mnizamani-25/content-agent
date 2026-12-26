# Daily-trading study (Dec 2026): not live

Question: can the bot trade without the "SPY above its 50-day average" filter, with choices most days and a higher win rate?

Data: Robinhood daily bars, 2008 to 2026-12-21, 31 ETFs plus inverse and safe-haven funds (JSON path in `LONG_BARS`).
Signals on the close, fills at the next open with 0.05% cost each way, next-day cash settlement.

| Step | Trained on | Then tested on unseen |
|---|---|---|
| `round1.py` | 2009-2015 | 2016-2018 |
| `round2.py` | 2009-2018 | 2019-2021 |
| `round3.py` | 2009-2021 | 2022-2023 |
| `final.py` | locked | 2024-2026 |

The final exam was opened twice: a sizing bug (half-size buys randomly rejected) was found by `check.py` after the first look,
fixed, and every round re-run with the same selection rules. `check.py` re-implements the winner separately and matches trade for trade.

Winner: stock ETFs whose 50-day average is above their 200-day; buy when the close is in the lower half of the day's range,
strongest (furthest above the 200-day) first; 3 positions, smaller in jumpy funds; sell after a close more than 0.5% above cost,
more than 10% below cost, or after 30 trading days.
