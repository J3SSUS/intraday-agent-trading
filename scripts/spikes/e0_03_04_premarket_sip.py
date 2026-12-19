"""E0.3 and E0.4: pre-market on IEX, SIP history, and IEX versus SIP volume."""
from datetime import datetime
from zoneinfo import ZoneInfo

from _alpaca import bars

NY = ZoneInfo("America/New_York")
for symbol in ("SPY", "AAPL"):
    vol = {}
    for feed in ("iex", "sip"):
        try:
            # 2026-12-16, from 04:00 to 16:00 ET (UTC-5)
            b = bars(symbol, "2026-12-16T09:00:00Z", "2026-12-16T20:59:00Z", feed=feed)
        except RuntimeError as e:
            print(symbol, feed, e)
            continue
        h = [(datetime.fromisoformat(x["t"].replace("Z", "+00:00")).astimezone(NY), x["v"]) for x in b]
        pre = [(t, v) for t, v in h if (t.hour, t.minute) < (9, 30)]
        reg = {t: v for t, v in h if (t.hour, t.minute) >= (9, 30)}
        vol[feed] = reg
        first = f", first {pre[0][0]:%H:%M}" if pre else ""
        print(f"{symbol} {feed}: pre-market {len(pre)}/66 bars{first}",
              f"| regular {len(reg)}/78, volume {sum(reg.values()):,}",
              f"| pre-market volume {sum(v for _, v in pre):,}")
    if len(vol) == 2 and vol["sip"]:
        r = sorted(vol["iex"].get(t, 0) / v for t, v in vol["sip"].items() if v)
        print(f"{symbol}: IEX/SIP per bar: min {r[0]:.2%}, median {r[len(r)//2]:.2%}, max {r[-1]:.2%}")
