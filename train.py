import json, os, time, urllib.request
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GB

BASE = os.getenv("API_BASE", "https://crossoutdb.com/api/v1")
HORIZONS = {"6": 6, "48": 48, "168": 168, "336": 336}  # hours
cache = {}

def get(path):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "crossout-resell-advisor (personal project)"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)

def lower(d):
    return {k.lower(): v for k, v in d.items()}

def items(n=120):
    keys = ("sellprice", "buyprice", "selloffers", "buyorders")
    found = [lower(x) for x in get("/items")]
    found = [d for d in found if not d.get("removed") and all((d.get(k) or 0) > 0 for k in keys)]
    return sorted(found, key=lambda d: -min(d["selloffers"], d["buyorders"]))[:n]

def history(item_id):
    """Hourly prices for 90 days. Only downloads what the cache is missing."""
    h = cache.setdefault(str(item_id), {})
    floor = int(time.time()) // 3600 - 90 * 24
    since = max((int(k) for k in h), default=floor) * 3600
    for r in get(f"/market-all/{item_id}?startTimestamp={since}"):
        if isinstance(r, dict):
            d = lower(r)
            r = [0, d["sellprice"], d["buyprice"], d["selloffers"], d["buyorders"], 0, d["unixdatetime"]]
        if r[1] > 0 and r[2] > 0:
            h[str(int(r[6]) // 3600)] = r[1:5]
    for k in [k for k in h if int(k) < floor]:
        del h[k]
    if not h:
        return None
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
    for d in items():
        try:
            r = history(d["id"])
            if r:
                series.append((features(*r), np.log(r[1][:, 0]), r[0]))
                result.append({"n": d["name"], "s": d["sellprice"] / 100, "b": d["buyprice"] / 100,
                               "so": d["selloffers"], "bo": d["buyorders"], "p": {}})
        except Exception as e:
            print("skipped", d["name"], e)
        time.sleep(1)  # be polite to the community server
    if not result:
        raise SystemExit("No data received; keeping the previous site.")
    json.dump(cache, open("history.json", "w"))
    for key, h in HORIZONS.items():
        parts = [(F[168:-h], np.clip(ls[168 + h:] - ls[168:-h], -.7, .7), first + np.arange(168, len(ls) - h))
                 for F, ls, first in series if len(ls) > 168 + h]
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
