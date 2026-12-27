# Crypto practice bot (fake money only)

Runs every hour from a Claude scheduled task on the owner's Alpaca **paper** account, Dec 27 to Dec 30 2026 (3 days). `run.py` reads Alpaca's
answers from the session's own transcript, `bot.py` decides, the task places exactly the listed orders. Real money is refused in code.

- `main`: tested daily dip rule, 20 coins, up to 3 trades of $33, only while Bitcoin is above its 100-day average (see ../research/crypto).
- `quick`: hourly dips in 6 coins, up to 3 trades of $15, only to test the machinery. This kind of trading loses money in the backtest.
- Quick trades stop and are sold at `TRIAL_END`. Orders whose id starts with neither `main-` nor `quick-` are never touched.
