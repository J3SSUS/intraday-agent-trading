"""E0.6: history of stocks that stopped trading."""
from _alpaca import PAPER, bars, get

for s, start, end in (("TWTR", "2022-10-03", "2022-11-05"), ("ATVI", "2023-09-18", "2023-10-20"),
                      ("SIVB", "2023-02-15", "2023-03-20"), ("FRC", "2023-04-10", "2023-05-10")):
    try:
        b = bars(s, start, end)
        print(s, f"{len(b)} bars", (b[0]["t"], b[-1]["t"], "last close", b[-1]["c"]) if b else "")
    except RuntimeError as e:
        print(s, e)
    try:
        a, _ = get(f"{PAPER}/v2/assets/{s}")
        print("   asset:", a["status"], a["exchange"], a["name"])
    except RuntimeError as e:
        print("   asset:", e)
inactive, _ = get(f"{PAPER}/v2/assets", status="inactive", asset_class="us_equity")
print("Inactive assets listed:", len(inactive))
