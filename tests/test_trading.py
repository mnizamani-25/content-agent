from trading.engine import prepare, simulate, rsi
import numpy as np


def _bars(closes, start_day=0):
    rows = []
    for k, c in enumerate(closes):
        d = np.datetime64("2024-01-01") + np.timedelta64(start_day + k, "D")
        rows.append([str(d), c, c * 1.01, c * 0.99, c, 1000])
    return rows


def test_rsi_bounds():
    r = rsi(np.array([1, 2, 3, 2, 1, 2, 3, 4], dtype=float), 2)
    assert np.isnan(r[0]) and np.nanmin(r) >= 0 and np.nanmax(r) <= 100


def test_dip_in_uptrend_buys_then_sells():
    up = list(np.linspace(100, 200, 260))
    dip = up + [195, 190, 200, 210, 215, 220]
    u = prepare({"SPY": _bars(up + [201] * 6), "XLK": _bars(dip)})
    st = simulate(u, u["XLK"]["d"][255])
    syms = [t["symbol"] for t in st["trades"]] + list(st["positions"])
    assert "XLK" in syms


def test_no_buys_when_spy_below_50_day():
    down = list(np.linspace(200, 100, 260))
    up = list(np.linspace(100, 200, 260))
    u = prepare({"SPY": _bars(down), "XLK": _bars(up[:-2] + [190, 185])})
    st = simulate(u, u["XLK"]["d"][250])
    assert not st["trades"] and not st["positions"] and not st["next_buys"]
