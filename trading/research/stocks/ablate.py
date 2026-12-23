"""What each indicator adds: take the final screener apart one piece at a time. Edge = extra 5-day return per pick over the average stock in the pool."""
from screen import *
E, F, Q, R = setup(); P = lambda k, s=1: pct(s * M[k], E); mo, dip, md, fb = P('mom12'), (P('rsi2', -1) + P('ret5v', -1)) / 2, P('mhist', -1), P('fib60')
A = {'final screener': ('mom12up', 'rsi2<30', 'trending(adx>20)', mo + .5 * dip + .5 * md), 'without RSI filter': ('mom12up', 'none', 'trending(adx>20)', mo + .5 * dip + .5 * md), 'without MACD in ranking': ('mom12up', 'rsi2<30', 'trending(adx>20)', mo + .5 * dip),
     'without ADX trend strength': ('mom12up', 'rsi2<30', 'any', mo + .5 * dip + .5 * md), 'without yearly momentum': ('any', 'rsi2<30', 'trending(adx>20)', .5 * dip + .5 * md),
     '+ Fibonacci depth in ranking': ('mom12up', 'rsi2<30', 'trending(adx>20)', mo + .5 * dip + .5 * md + .5 * fb), '+ must be at Fib 38-62% zone': ('mom12up', 'fib60_38-62', 'trending(adx>20)', mo + .5 * dip + .5 * md), '+ must sit on a Fib level': ('mom12up', 'fib60_near_level', 'trending(adx>20)', mo + .5 * dip + .5 * md),
     'MACD bullish cross instead of RSI': ('mom12up', 'macd_cross', 'trending(adx>20)', mo + .5 * dip + .5 * md), 'classic RSI(14)<45 instead': ('mom12up', 'rsi14<45', 'trending(adx>20)', mo + .5 * dip + .5 * md)}
print(f'{len(syms) - 1} stocks'); PER = [('2000-10-02', '2008-12-31'), ('2009-01-02', '2016-12-30'), ('2017-01-03', '2026-12-21')]
for k, (a, b, c, r) in A.items():
    x = [measure(combine(E, a, b, c, Q), r, F, *p) for p in PER]; w = measure(combine(E, a, b, c, Q), r, F, '2009-01-02', '2026-12-21')
    print(f"{k:36s}" + '  '.join(f"{p[0][:4]}-{p[1][2:4]} {m['edge']*100:+.2f}%" for p, m in zip(PER, x)) + f"  | 2009-26 {w['edge']*100:+.2f}% (t {w['t']:+.1f}), names on {w['cover']*100:.0f}% of days")
i = T - 1; v = np.sort(np.nan_to_num(np.where(M['n'][i] >= 252, M['dvol'][i], np.nan)))[::-1]; print(dates[i], '100th most-traded: $%.0fM a day' % (np.sort(np.nan_to_num(M['dvol'][i][1:]))[::-1][99] / 1e6))
r = np.where(combine(E, 'mom12up', 'rsi2<30', 'trending(adx>20)', Q), np.round((mo + .5 * dip + .5 * md).astype(float), 5), np.nan)[i]; print('picks on that close:', [(str(syms[j]), round(float(r[j]), 2), round(float(M['rsi2'][i, j]), 1), round(float(M['adx'][i, j]), 1)) for j in np.argsort(-np.nan_to_num(r, nan=-9)) if not np.isnan(r[j])])
