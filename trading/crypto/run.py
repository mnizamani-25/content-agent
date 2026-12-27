"""Hourly run of the practice crypto bot, inside a Claude session that has just called the Alpaca PAPER tools.

  python3 -m trading.crypto.run

It reads the raw tool answers from this session's own transcript, so nobody has to copy numbers by hand. Needed calls, all from the last 30
minutes: get_account_info, get_all_positions, get_orders (status all), get_crypto_bars 1Day and get_crypto_bars 1Hour.
Prints JSON: ok, sells, buys, send (True once a day and at the end of the trial) and text.
"""
import glob, json, os, re, sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from trading.crypto.bot import COINS, QUICK_COINS, TRIAL_END, coin, plan, score

PAPER = "mcp__Alpaca_Paper_Trading__"
NEED = ("get_account_info", "get_all_positions", "get_orders", "1Day", "1Hour")


def answers(path, now, age=timedelta(minutes=30)):
    """Latest fresh answer per call, from the paper tools only."""
    calls, out = {}, {}
    for line in open(path):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        for b in (e.get("message") or {}).get("content") or [] if isinstance((e.get("message") or {}).get("content"), list) else []:
            if b.get("type") == "tool_use" and b["name"].replace("-", "_").startswith(PAPER):      # tasks may spell the connector with dashes
                n = b["name"][len(PAPER):]; calls[b["id"]] = b["input"].get("timeframe", "1Hour") if n == "get_crypto_bars" else n
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in calls:
                if now - datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00")) > age:
                    continue
                s = b["content"] if isinstance(b["content"], str) else "".join(x.get("text", "") for x in b["content"])
                m = re.search(r"saved to (\S+?\.(?:txt|json))", s[:2000]); key = calls[b["tool_use_id"]]; out.pop(key, None)
                try:
                    out[key] = json.loads(open(m.group(1)).read() if m and not s.startswith("{") else s)["data"]
                except (ValueError, KeyError, OSError):
                    pass
    return out


def report(now, got):
    miss = [n for n in NEED if n not in got]
    if miss:
        return dict(ok=False, sells=[], buys=[], send=False, text="Missing a fresh answer from Alpaca: " + ", ".join(miss) + ". Nothing is traded.")
    orders = got["get_orders"]["result"]
    r = plan(got["get_account_info"], [got["1Day"]], [got["1Hour"]], got["get_all_positions"]["result"], orders, now, True)
    for key, want in (("1Day", COINS), ("1Hour", QUICK_COINS)):
        gone = [c for c in want if c not in {coin(s) for s in got[key]["bars"]}]
        if gone:
            r["text"] += f"\nNo {key} prices for {', '.join(gone)}."
    local = now.astimezone(ZoneInfo("America/Chicago")); lines = []
    for rule, name in (("main", "Main strategy"), ("quick", "Quick test trades")):
        d = [x[2] for x in score(orders) if x[0] == rule]
        lines.append(f"{name}: {len(d)} finished, {sum(x > 0 for x in d)} won, {sum(d):+.2f} dollars after fees." if d else f"{name}: no finished trades yet.")
    r["send"] = r["ok"] and (local.hour == 20 or now >= TRIAL_END)
    r["text"] = f"Crypto practice (fake money), {local:%b} {local.day}, {local:%I:%M %p %Z}".replace(", 0", ", ") + "\n" + "\n".join(lines + [r["text"]])
    return r


if __name__ == "__main__":
    now = datetime.now(timezone.utc)
    files = sorted(glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl")), key=os.path.getmtime)
    print(json.dumps(report(now, answers(files[-1], now)) if files else dict(ok=False, sells=[], buys=[], send=False, text="No session record found."), indent=1))
