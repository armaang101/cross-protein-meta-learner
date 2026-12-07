import json, sys, time, os, urllib.request, urllib.error, urllib.parse, re

SEEDS = {
    "Hou2026": "DOI:10.1101/2025.04.25.650688",
    "Gordon2024": "DOI:10.1101/2024.10.03.616542",
    "Pugh2025": "DOI:10.1101/2025.05.20.655154",
    "Fournier2024": "DOI:10.1101/2024.09.23.614603",
    "Weinstein2022": "SEARCH:Non-identifiability and the Blessings of Misspecification in Models of Molecular Fitness",
    "ProGen2": "ARXIV:2206.13517",
}
KW = re.compile(r"scal|model size|parameter|larger model|inverse|non-?monoton|toy|analytic|solvable|theor|peak|optimal size|capacity|overfit|memoriz|phylogen|MSA depth|N_?eff|homolog", re.I)

def get(url):
    for i in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(15 * (i + 1)); continue
            raise
    raise RuntimeError("rate limited: " + url)

path = sys.argv[1]
out = json.load(open(path)) if os.path.exists(path) else {}
for name, pid in SEEDS.items():
    if name in out:
        continue
    try:
        if pid.startswith("SEARCH:"):
            r = get("https://api.semanticscholar.org/graph/v1/paper/search?limit=1&fields=title&query=" + urllib.parse.quote(pid[7:]))
            pid = r["data"][0]["paperId"]; print(name, "->", r["data"][0]["title"], file=sys.stderr)
        rows, off = [], 0
        while True:
            r = get(f"https://api.semanticscholar.org/graph/v1/paper/{pid}/citations?fields=title,year,venue,externalIds,abstract,publicationDate&limit=100&offset={off}")
            rows += [c["citingPaper"] for c in r.get("data", [])]
            if "next" not in r or off > 2000:
                break
            off = r["next"]; time.sleep(4)
        out[name] = rows
        print(name, len(rows), file=sys.stderr)
        json.dump(out, open(path, "w"), indent=1)
    except Exception as e:
        print(name, "FAILED", e, file=sys.stderr)
    time.sleep(5)

seen = set()
for name, rows in out.items():
    for p in rows:
        t = p.get("title") or ""; a = p.get("abstract") or ""
        if t in seen:
            continue
        if KW.search(t) or (re.search(r"scal|model size|toy|analytic|solvable|theor|inverse", a, re.I) and re.search(r"fitness|variant|mutation", t + a, re.I)):
            seen.add(t)
            print(f"[{name}] {p.get('publicationDate') or p.get('year')} | {t} | {p.get('venue')} | {p.get('externalIds')}")
