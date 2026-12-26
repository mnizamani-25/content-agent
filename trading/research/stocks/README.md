# Stock screener and stock strategy study (Dec 2026): not live

Question: is there a screener plus rules for single stocks (not only ETFs) with choices most days?

**Data:** Robinhood daily bars, Sep 1999 to 2026-12-21. 229 companies for tuning, 110 more kept aside for `transfer.py`.
`data.py` repairs splits the feed missed before 2008 and removes wrong prints. Paths come from `STOCK_BARS`.
Only the 100 most-traded names *on that day* can be picked. Signals on the close, buys and sells at the next open, next-day cash settlement,
costs per side 0.30% before April 2001, 0.12% to 2004, 0.08% to 2009, 0.05% after. Dividends are not counted.

| Step | Trained on | Then tested on unseen |
|---|---|---|
| `round_screen.py` / `round_strat.py` 1 | 2000-2008 | 2009-2013 |
| 2 | 2000-2013 | 2014-2018 |
| 3 | 2000-2018 | 2019-2023 |
| final | 2000-2023 | `final.py`: 2024-2026, opened once |

**Screener** (saved in Robinhood as "Bot - Stock Trend Dip"): price a month ago above a year ago, ADX(14) > 20, RSI(2) < 30.
Rank = 12-month momentum + half weight on the dip (RSI 2 and 5-day fall) + half weight on MACD being under its signal line.
Robinhood's scanner counts only about half to two-thirds of full volume, so its $450M cutoff is loose on purpose; the exact top-100 cut belongs in code.

**Rules (main):** 3 positions, smaller above 2% daily volatility; sell at the next open after RSI(2) > 90, a close 6% above cost, 10% below cost, or 20 trading days.

| Unseen years chained, 2009-2026 | Per year | Win rate |
|---|---|---|
| Tuning list (229 stocks) | +15.8% | 68.7% |
| Wider list (339), rules frozen: the fairest number | +14.2% | 67.2% |
| Random picks, same exits, wider list | +6.2% | |
| SPY, price only (dividends add about 2%) | +12.5% | |

Locked exam 2024-2026, tuning list: +22.3%/yr, 63.3% wins, worst drop -16% (SPY +15.7% price only, -19%). Wider list: +20.4%, 61%, -27%.

**Indicators asked about** (`ablate.py`, 2009-2026 extra 5-day return per pick): screener +0.23%; Fibonacci 38-62% zone -0.04%; sitting on a Fibonacci level +0.04%;
MACD bullish cross 0.00%; adding or dropping MACD in the ranking makes no real difference.

**Weak points**
- Companies that went bankrupt or were bought are missing from the feed, which flatters any dip-buying rule.
- The stock list was written from memory in 2026. Using only the 2008 giants, the main rule trails SPY in 2014-2018, 2019-2023 and 2024-2026.
- The 2000-2008 training results (+50%/yr) are not believable as a forecast: the edge has shrunk to about a third since.
- Round 1 was run three times: after adding era costs and a worst-block score, and after fixing tie-breaking. This was before the exam was opened.
- `league.py` shows every period at once, so the 2009-2023 "unseen" windows are only unseen by the tuning code.

Checks: `check.py` is a separate rebuild and matches all 1,144 trades in three periods. `nolook.py` rebuilds 9,360 indicator values without future data, none differ.

**Checking positions during the day** (`hr_*.py`, Dec 2026). Question: sell at +6% / -10% when an hourly check sees it, instead of judging the close once a day?
Robinhood only has real hourly prices for the last year, and refuses stop, limit and OCO orders on fractional shares.
- Real hourly prices, Dec 22 2025 to Dec 21 2026: hourly +21.6%, once a day +44.1%. In 60 reruns without a random 15% of stocks: +19.9% against +28.0%, hourly better in 20%.
- 2009-2026, hours modelled from each day's open, high, low and close (shapes borrowed from real days of other stocks): 120 reruns, hourly +19.8%/yr against
  +18.8%, better in 63%, 80% of gaps between -2.2 and +4.2 points. Per signal it is 0.15% a trade worse. On the last year the model gave +23.0% where real prices
  gave +19.9%, so it flatters hourly checks by more than the gap it finds.
- What does change: win rate +1.4 points, losses beyond 12% fall from 5.8 to 3.5 a year. Worst trade (-28% to -26%) and worst drop (-27%) barely move: they come from overnight gaps.
- Decision: not switched on. Taking only profits hourly looked best (+1.6 points, better in 77%) but was the pick of six variants and is no better per signal.

**When a stock crosses a line, and who could hold the exit for us** (`ex_*.py`, Dec 2026). 54,788 trades (every passing stock, every day, 2009-2026) and 100-150 reruns without a random 15% of stocks.
- Closed above +6%: sold next morning at +8.3% on average, 19% under +6%, 0.8% at a loss. Closed below -10%: sold at -11.8% on average, 13% worse than -15%, 2.8% worse than -20%.
- Only touched +6% (7.5% of trades): kept, 83% still won, average +4.9%. Only touched -10% (8.1%): kept, average -7.2%, 56% did better than -10%.
- Looking again at the open and keeping what came back inside the lines: no gain (+18.9%/yr both ways).

| Plan, 2009-2026 | Per year | Win rate | Losses over 12% a year | Worst drop |
|---|---|---|---|---|
| Now: +6% / -10% judged on the close, sold next morning | +18.9% | 67.2% | 5.8 | -27% |
| +4% / -10% judged on the close | +21.0% | 69.8% | 5.5 | -27% |
| +6% and -10% rest at the broker | +17.6% | 68.1% | 1.1 | -29% |
| -10% stop rests at the broker | +16.2% | 64.5% | 1.2 | -30% |
| Decide and trade just before the close | +16.0% | 67.6% | 5.6 | -30% |

These share the hindsight of the stock list: read the gaps between plans, not the levels.
- **+4% instead of +6%** (`ex_tp.py`, `ex_grid.py`): second best of 60 plans on 2009-2017, then better in 81% of reruns on 2018-2026 and in 13 of 17 years. Win rate +2 to +7 points in every period tried.
  Trade by trade it gives up 0.04% (t -1.7) and is 0.6 days shorter, so expect more wins and about the same return, not the extra 2 points. Touched +6% but unsold falls from 7.5% to 1.9%. Switched on 2026-12-23; `ex_new.py` has every period and year with the live rule.
- **Missed mornings** (`ex_rel.py`): 5% missed costs 0.3 points a year, 10% costs 0.6, a week down four times a year 0.3. All inside the noise; a backup run that catches 9 in 10 brings it to zero.
- **Whole shares** (`ex_fin.py`): the middle share price is $196, so a third of the account buys a whole share in 1% of trades at $75, 51% at $1,000 and 80% at $2,000.

Brokers, checked Dec 23 2026 through web search and their published packages (their sites are not reachable from here):
- Robinhood: take profit / stop loss orders are whole shares only, and its order preview refuses stop and limit orders on fractions.
- Alpaca: stop and limit orders on fractions, for that day only; one order per share, no OCO or bracket on fractions. API keys, no minimum. Its Claude Live connector cannot place orders.
- Public: limit orders on fractions ($5 minimum), brackets whole shares only. Trades through its own link, not through the listed Claude connector.
- Webull: fractions by market order only through the API; its Claude connector drafts orders that a person confirms.
- Interactive Brokers: fractions not supported in its API; hands-off AI trading needs 10 reviewed trades of $100 or more first and a new sign-off every 7 days.
- eToro: its API can attach a stop and a target to an order, but US access is not confirmed and its Claude connector only reads.
- Zapier has an Alpaca app but no Robinhood app, and its scheduler is not in the free plan.

**What raises the win rate and the profit?** (`id_*.py`, Dec 23 2026). About 140 changes, each tried alone on top of the live rule, picked from published research and from the bot's own weak spots.
379 stocks, 24 to 40 reruns without a random 15% of stocks; the second list (339 stocks) for the best ones. Each cell: per year / win rate / worst drop.

| Change | 2009-2017 | 2018-2026 | Verdict |
|---|---|---|---|
| Live rule | +18.3 / 71 / -23 | +23.8 / 69 / -27 | |
| Buy half a slot more, once, after a close 5% under cost | +21.2 / 74 / -23 | +25.7 / 72 / -30 | best find, see below |
| Full size when the VIX is over 20 | +18.9 / 71 / -24 | +30.6 / 69 / -34 | more return, more risk |
| Sell line +2% | +17.8 / 74 / -22 | +25.2 / 73 / -22 | more wins, but behind live once costs double |
| Sell line +1% | +18.2 / 77 / -22 | +23.6 / 75 / -23 | same, more so |
| 4 or 5 positions instead of 3 | +19.6, +19.8 | +22.6, +21.2 | no real difference |
| 1 or 2 positions | +15.2, +15.8 | +22.2, +22.3 | worse |
| Half now, half later (never more than a slot) | +14 to +15 / 77-78 | +18 to +20 / 75 | more wins, less money |
| Wait for a further 1% dip that day | +19.9 | +19.1 | no |
| Stop at -5% instead of -10% | +16.8 / 66 | +26.5 / 62 | fewer wins, no steady gain |
| Idle cash in SPY, after costs | +19.6 / 71 / -24 | +23.2 / 69 / -35 | no |
| Learning model that skips the worst 20% | +15.5 (2012-17) against +18.5 | +23.5 against +23.9 | no |
| Skip stocks around earnings reports | 2018: -14.4 against -5.5 | 2021-24: +16.8 against +19.0 | no |

- **The extra buy** (`extra`, `lists`): on 2009-2026 it adds 2 to 3 points a year on both lists and 3 points of win rate (70 to 73). The extra money earned +1.1% to +1.3% a trade by itself (t 3.2 to 4.4).
  Weak spots: worst drop 2 to 5 points deeper, worst single day -9.9% against -8.0%, up to half the account in one falling stock. On the 339 list it was not better in 2018-2026 (45% of reruns) or in the last
  year, and on the big companies of 2008 it added nothing after 2017. Not switched on; needs the owner's yes.
- **Market fear** (`fear`): dips bought with the VIX under 15 earned +0.2 to +0.4% and won 65-66%; over 20 they earned +1.2 to +1.6% and won about 73%. True in both halves, as the liquidity research says.
- **Earnings** (`id_earn.py`, real report dates for 2018 and 2021-2024): a report in the first days of holding doubles the big losses (9.5% of trades against 4.4%), but skipping those stocks did not help the account.
- **Learning model** (`id_learn.py`): sorted trades no better than a coin toss in 2012-2017 and slightly better after (AUC 0.53-0.54). The account did not gain.
- About 140 tries means the best few look better than they are. Read the verdicts, not the decimals.

**How many times a day should the bot look at its positions?** (`ck_*.py`, Dec 23 2026). The live rule (+4% / -10%, judged on the close, sold next morning) plus extra looks that sell on the spot when a line is crossed.
Real hourly prices for Dec 22 2025 to Dec 21 2026 (the feed only has filler before that), and 2009-2026 with modelled hours: the same model gave the last year's gaps to within 0.05% a trade of the real hours (`ck_model.out`).
Averages of reruns without a random 15% of stocks; 379 stocks, so compare the rows and not the levels. Hours are Eastern.

| Looks a day | 2009-2026: per year / won / worst drop | better than now in | the bot's own 161 stocks | last year, real hours |
|---|---|---|---|---|
| 1 (now) | +20.8 / 70 / -27 | | +18.6 | +40.3 |
| 2 (and 1pm) | +18.1 / 70 / -28 | 12% | +17.3 | +35.5 |
| 3 (and 1pm, 3pm) | +18.0 / 70 / -29 | 16% | +17.0 | +40.0 |
| 4 (and 12, 2, 3pm) | +18.1 / 71 / -28 | 19% | +17.1 | +31.6 |
| every hour | +16.9 / 71 / -30 | 8% | +16.7 | +19.0 |

- Taking only profits at the extra looks: +17.0 to +18.2. Only losses: +19.9 to +20.3 in 2009-2026, but clearly worse on the last year's real hours (+22.6 to +29.3 against +40.3).
- Why: a stock past +4% at a look was sold on the spot at +5.3% on average, and at +5.6% by waiting for the next morning. One past -10% went at -11.7% on the spot and -11.0% by waiting. Same sign in 2009-2017 and 2018-2026.
- An emergency brake that only day looks use (-8% to -25%) and higher profit lines (+6% to +15%) did not beat the live rule either (`ck_brake.out`). Nor did any single hour from 10am to 3pm.
- Decision: the extra runs look and report (`trading/check.py`), they do not sell.

**YouTube strategies and two GitHub projects** (`videos/`, Dec 26 2026). Six research agents collected about 200 rule cards on well-known trading videos. YouTube cannot be opened from here, so the rules come from
descriptions, the creators' own sites and independent re-tests, not from watching. Same tester, costs and 379 stocks as above. Per year / won, 2009-2017 | 2018-2026. The live rule is about +18 / 71% | +24 / 69%.

- **164 rules as their own account** (`yt_rules*.py`): none beat the live rule in both halves. Closest: 12-month momentum plus trend (+24.8 | +13.9, drop 49%), Weinstein stages (+22.7 | +16.4, drop 52%).
- **Advertised win rates:** the "86%" MACD set-up won 51% | 45% of trades, the "87%" one 67% | 64%, the "89%" golden zone 60% | 58% (no better than a made-up zone).
- **Day trading** (`yt_day.py`, `yt_dayd.py`): 28 set-ups on real 5-minute bars from Feb 23 2026 lost or came out flat after costs.
- **Exits, filters, rankings, stops and sizes on the live bot** (`yt_bot.py`, `yt_manage.py`): nothing better in both halves, apart from the looser dip below.
- **AutoHedge** (github.com/The-Swarm-Corporation/AutoHedge): AI prompts for Solana crypto, no tested rules or results. Nothing to test.
- **Vibe-Trading** (github.com/HKUDS/Vibe-Trading): 449 of its 458 price and volume formulas scored (`gh_score.py`; 9 could not be read or were almost empty). Many sort trades better than chance, mostly by finding stocks
  that swing more. The best ones, chosen on 2009-2017 only, did not clearly beat the live ranking (`gh_top.py`). Neither did its season, weekday, volatility and indicator guides (`gh_rules.py`).

**Three rounds on the one candidate: a looser dip** (`three.py`, `luck.py`). The live bot buys when RSI(2) is under 30.

| Test | Live, 30 | 50 | 60 |
|---|---|---|---|
| 1. All 379 stocks, 100 reruns | +18.2 / 71 \| +24.1 / 69 | +18.6 / 71 \| +28.4 / 70 | +19.8 / 71 \| +30.1 / 69 |
| 2. The bot's 161 stocks | +19.3 \| +18.5 | +22.7 \| +23.4 | +21.4 \| +24.1 |
| 2. Big companies of 2008 (least hindsight) | +16.9 \| +9.6 | +16.5 \| +9.1 | +16.8 \| +8.7 |
| 2. Last 3 years | +29.6 | +44.7 | +47.1 |
| 3. Three times the costs | +13.1 \| +18.8 | +13.3 \| +22.2 | +14.3 \| +23.7 |
| 3. Every second pick missed | +19.6 \| +17.7 | +18.1 \| +19.5 | +18.6 \| +16.1 |

- Better than live in 8 (limit 50) and 12 (limit 60) of 17 years. Without 2026 the gain is +1.4 and +2.0 points a year, with ranges that include zero (-1.4 to +4.1, -1.0 to +4.9).
- The win rate does not change (69-71%). Trades that lose more than 12% rise from 7.7% to 9.2-9.5% in 2018-2026.
- Decision: live rule unchanged. The gain is missing on the list with the least hindsight, leans on 2026, and is the best of several hundred tries. Limit 50 to 60 is worth another look once there are live trades to compare.
- The scripts expect the bar files in the scratch folder named in `videos/r.sh`; they are not in the repo.
