# Stock trend-dip trading bot

Backup copy of the live code, used only when the private stock-trading-bot repository cannot be opened. The research files (`research/`) are kept there only.
Separate from the video pipeline. Trades a small ($75) Robinhood account once every weekday.
It replaced the ETF dip-buy bot (`engine.py`, retired) on 2026-12-23, before that bot had placed any order.

## Rules (`stocks.py`)
- **Pool:** the 100 stocks with the most dollars traded a day (60-day median), taken from `stock_pool.json`.
- **Buy** when the price a month ago is above the price a year ago, ADX(14) is above 20 and the 2-day RSI is below 30.
  Best score first: 12-month momentum, plus half weight on the dip, plus half weight on MACD being below its signal line.
- **Size:** at most 3 positions, each about a third of the account, less in stocks that move more than 2% a day. At most $30 an order.
- **Sell** when the 2-day RSI is above 90, a close is 4% above or 10% below cost, or after 20 trading days.
- Decided on one day's close, traded the next morning. There is no market filter. A stock sold that morning can be bought back if it still passes.

Robinhood screener: "Bot - Stock Trend Dip" shows roughly the same list on the phone. The bot does its own exact ranking.

## Backtests (`research/stocks/`, daily bars, costs included, dividends not)
| | a year | trades won | worst drop |
|---|---|---|---|
| These rules, 2009 to 2026, 339 stocks | +18.8% | 69% | -28% |
| Same, last three years | +20.2% | 67% | -26% |
| The cautious number: +6% sell line, only years the tuning had not seen | +14.2% | 67% | -28% |
| SPY 2009 to 2026, price only | +12.5% | - | - |

With today's most-traded names added (379 stocks) these rules gave +21.8% a year from 2009, 70% won, worst drop -29%.
The sell line moved from +6% to +4% on 2026-12-23: more wins, but trade by trade it earns about the same, so don't count on the extra return.
Using only the giants of 2008 they trail SPY from 2014 on. These lists only hold companies that still exist, so real results are likely to be lower.
A 15% automatic stop would have paused buying about 9 times from 2009 to 2026.

## The daily run
A scheduled Claude task runs three times each weekday. Times are US Central, the owner's clock, in the messages too (the market is open 8:30 AM to 3 PM Central).
- **8:41 AM:** sells, then buys.
- **11:41 AM:** the backup. It only trades if the morning run did not: the script refuses to place orders when the bot already has orders that day.
  With nothing to trade it sends a position check (below).
- **2:41 PM:** a position check.

Every run sends one Telegram message on a day the market is open.
```
python3 -m trading.daily --today YYYY-MM-DD --portfolio p.json --positions pos.json --quote spy.json --orders o.json --bars b1.json --bars b2.json --bars b3.json
```
The files are Robinhood's answers from get_portfolio, get_equity_positions, get_equity_quotes (SPY), get_equity_orders (all orders since
`live_start`, not only the bot's) and get_equity_historicals (daily, SPY and every stock in `stock_pool.json`, about 19 months).
It prints the sells and buys. It prints `"ok": false` and no orders if prices are old or missing, or if it already traded that day.
Shares the owner bought by hand are never sold, and those stocks are not bought.

**The position check (`check.py`)** gives the day's orders, each position's gain and sell lines, and which ones the next morning run
would sell if the day closed there. It never trades: looking 2, 3 or 4 times a day, or every hour, and selling on the spot earned 1 to 4 points a
year less than selling the morning after the close (2009 to 2026, `research/stocks/README.md`).
```
python3 -m trading.check --today YYYY-MM-DD --portfolio p.json --positions pos.json --quotes q.json --orders o.json --bars b.json
```
Here the quotes and daily prices cover SPY and every stock held. With nothing held, leave out `--bars`.

**The price alerts (`alerts.py`)** cover the time between the runs. Robinhood watches the prices and notifies the owner's phone when a stock touches
one of the bot's sell lines. Alerts never sell; the close still decides. After trading, the morning run creates the alerts the open positions miss and
pauses its own old ones. It never changes an alert the owner made and never deletes one. On since 2026-12-26, with the owner's yes.
```
python3 -m trading.alerts --positions pos.json --orders o.json --alerts a.json
```

## Safeguards (`review.py`, `config.json`)
Rebuilt each run from the account's filled orders since `live_start`.
- **Automatic stop:** when the strategy's P&L falls 15% (`halt_drawdown`) from its peak, measured against
  the money in the account, new buys stop; sells continue. To resume, set `halt_reset_date` to the resume date.
- **Add-money rule:** in the last 14 days, at least 3 closed trades, at least 60% won, a profit, and less
  than a 5% drawdown. The weekly summary then suggests a $25 deposit. It never moves money.
- **Weekly summary:** `python3 -m trading.review ... --weekly` adds what the same rules did on paper since `live_start`,
  and says when the stock list is older than 90 days and needs a refresh.

## Checks
`tests/test_trading_stocks.py`. The live code was also run against the research engine for 2013 to 2026: 1,265 trades, all identical.
