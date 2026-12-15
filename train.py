import json, os, time, urllib.request
from html.parser import HTMLParser
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GB

URL = "https://crosscalc.net/en/market-rush/"
HORIZONS = {"6": 6, "48": 48, "168": 168, "336": 336}  # hours
cache = {}

class Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cell = [], None
    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self.cell = []
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None
    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

def fetch():
    req = urllib.request.Request(URL, headers={"User-Agent": "crossout-resell-advisor (personal project, hourly)"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read().decode("utf-8")

def parse(page):
    """Returns {name: [sell, buy, sell lots, buy lots]}."""
    t = Table()
    t.feed(page)
    head = next((r for r in t.rows if any(c.startswith("Buy price") for c in r)), None)
    if not head:
        return {}
    cols = [next(i for i, c in enumerate(head) if c.startswith(n))
            for n in ("Item", "Sell price", "Buy price", "Sell lots", "Buy lots")]
    out = {}
    for r in t.rows:
        try:
            v = [float("".join(r[i].split())) for i in cols[1:]]
        except (ValueError, IndexError):
            continue
        if min(v) > 0:
            out[r[cols[0]]] = v
    return out

def history(name, row):
    """Adds this hour's price and returns up to 90 days, hour by hour."""
    h = cache.setdefault(name, {})
    now = int(time.time()) // 3600
    h[str(now)] = row
    for k in [k for k in h if int(k) < now - 90 * 24]:
        del h[k]
    hours = sorted(map(int, h))
    seq, prev = [], None
    for t in range(hours[0], hours[-1] + 1):
        prev = h.get(str(t), prev)
        seq.append(prev)
    return hours[0], np.array(seq, float)

def features(first, a):
    s, b, so, bo = a.T
    ls, n = np.log(s), len(s)
    cols = [ls - np.r_[np.full(min(k, n), ls[0]), ls[:-k]] for k in (1, 6, 24, 72, 168)]
    c = np.r_[0, np.cumsum(ls)]
    i = np.arange(1, n + 1)
    j = np.maximum(i - 168, 0)
    hr = first + np.arange(n)
    cols += [ls - (c[i] - c[j]) / (i - j), np.log(s / b), np.log1p(so), np.log1p(bo), ls, hr % 24, (hr // 24) % 7]
    return np.column_stack(cols)

def main():
    if os.path.exists("history.json"):
        cache.update(json.load(open("history.json")))
    series, result, quality = [], [], {}
    snap = parse(fetch())
    if not snap:
        raise SystemExit("No prices found on the page; keeping the previous site.")
    for name, row in sorted(snap.items(), key=lambda x: -min(x[1][2:]))[:150]:
        r = history(name, row)
        series.append((features(*r), np.log(r[1][:, 0]), r[0]))
        result.append({"n": name, "s": row[0], "b": row[1], "so": row[2], "bo": row[3], "p": {}})
    json.dump(cache, open("history.json", "w"))
    for key, h in HORIZONS.items():
        parts = [(F[24:-h], np.clip(ls[24 + h:] - ls[24:-h], -.7, .7), first + np.arange(24, len(ls) - h))
                 for F, ls, first in series if len(ls) > 24 + h]
        if not parts:
            continue
        X, y, t = (np.concatenate(p) for p in zip(*parts))
        cut = np.quantile(t, .8)
        train, test = t + h < cut, t >= cut  # test only on later, unseen time
        if train.sum() < 500 or test.sum() < 100:
            continue
        model = GB(loss="absolute_error", max_iter=150).fit(X[train], y[train])
        error = float(np.abs(model.predict(X[test]) - y[test]).mean())
        naive = float(np.abs(y[test]).mean())
        quality[key] = {"error": error, "naive": naive, "useful": error < naive}
        model.fit(X, y)
        low = GB(loss="quantile", quantile=.2, max_iter=150).fit(X, y)
        last = np.array([F[-1] for F, _, _ in series])
        mid = model.predict(last) if error < naive else np.zeros(len(last))
        for row, m, l in zip(result, mid, low.predict(last)):
            row["p"][key] = [round(float(m), 4), round(float(min(m, l)), 4)]
    os.makedirs("site", exist_ok=True)
    json.dump({"updated": int(time.time()), "quality": quality, "items": result}, open("site/data.json", "w"))

if __name__ == "__main__":
    main()
