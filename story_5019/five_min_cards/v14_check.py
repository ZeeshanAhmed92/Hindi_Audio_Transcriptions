"""v13 vs v14 verdict (user 2026-11-03 06:00), from score_tune40.json (both tags scored) and the ad test windows.
Rule, fixed before the run -- v14 wins only if ALL hold:
  1. tune40 topics >= 97.0% (v13 98.8%)         2. names >= 73.0% (v13 75.4%)      3. numbers >= 52% (v13 54%)
  4. context found >= 33/37 with <= 6 other chunks, misspelt found >= 32/37         (v13 34/37 wrong 4, 34/37)
  5. news after ads: >= 6 of the 8 31 Oct windows read by hand as ads followed by news get a news entry (v13: 0 of 8)
  6. true ad breaks: <= 3 of the 11 windows read by hand as ads only get a news entry
  7. news entries whose own "about" calls them an advert/promotion, on the ad test windows: <= max(1.5 x v13, v13 + 15)
  8. tune40 output tokens per card <= 1.05 x v13
   python v14_check.py   -> prints the table, writes v14_verdict.json {"winner": "v14" | "v13", ...}"""
import json, re, statistics

D = "/home/mediaplanet/.cache/five_min_cards"
NEWS_AFTER_ADS = ["284868741_03", "284870792_03", "285679816_04", "284870827_06", "285223091_09", "285223201_09",
                  "284870014_10", "285223164_11"]
ADS_ONLY = ["285225781_02", "284868812_08", "285225162_08", "285586202_08", "284868812_09", "284871318_09",
            "285223164_09", "285228238_09", "285228238_10", "284868597_11", "285228238_11"]
ADV = re.compile(r"\b(advert\w*|promot\w*|commercial|jingle|sponsor\w*|tagline|slogan|testimonial)\b", re.I)


def best(files, ids=None):
    out = {}
    for f in files:
        for l in open(f"{D}/{f}"):
            r = json.loads(l)
            if (ids is None or r["id"] in ids) and not r["card"].get("error"):
                out[r["id"]] = r
    return out


def news(r):
    return [x for x in r["card"].get("items", []) if isinstance(x, dict) and not x.get("ad") and (x.get("about") or "").strip()]


def tok(f):
    return statistics.mean(json.loads(l).get("out_tokens") or 0 for l in open(f"{D}/{f}") if json.loads(l).get("pass") == 1)


def pct(s):
    return float(re.search(r"([\d.]+)%", s).group(1))


def frac(s):
    a, b = s.split("/"); return int(a), int(b)


S = json.load(open(f"{D}/score_tune40.json"))
s13, s14 = S["v13"], S["v14"]
ids = set(open(f"{D}/v14_adtest_ids.txt").read().split())
c13, c14 = best(["cards_v13_31oct.jsonl", "cards_v13_276.jsonl"], ids), best(["cards_v14_adtest.jsonl"], ids)
na13 = sum(1 for w in NEWS_AFTER_ADS if w in c13 and news(c13[w])); na14 = sum(1 for w in NEWS_AFTER_ADS if w in c14 and news(c14[w]))
ao13 = sum(1 for w in ADS_ONLY if w in c13 and news(c13[w])); ao14 = sum(1 for w in ADS_ONLY if w in c14 and news(c14[w]))
adv13 = sum(1 for r in c13.values() for x in news(r) if ADV.search(x["about"]))
adv14 = sum(1 for r in c14.values() for x in news(r) if ADV.search(x["about"]))
n13 = sum(len(news(r)) for r in c13.values()); n14 = sum(len(news(r)) for r in c14.values())
adsum13 = sum(1 for r in c13.values() for x in r["card"].get("items", []) if isinstance(x, dict) and x.get("ad") and (x.get("about") or x.get("keywords")))
adsum14 = sum(1 for r in c14.values() for x in r["card"].get("items", []) if isinstance(x, dict) and x.get("ad") and (x.get("about") or x.get("keywords")))
t13, t14 = tok("cards_v13_e4b_tune40.jsonl"), tok("cards_v14_e4b_tune40.jsonl")
t13a, t14a = statistics.mean(r.get("out_tokens") or 0 for r in c13.values()), statistics.mean(r.get("out_tokens") or 0 for r in c14.values())
cx, cm = frac(s14["context"]["relevant_found"]), frac(s14["misspelt"]["relevant_found"])
rules = {
    "1 topics >= 97.0%": pct(s14["topics_findable"]) >= 97.0,
    "2 names >= 73.0%": pct(s14["names_in_english"]) >= 73.0,
    "3 numbers >= 52%": pct(s14["numbers_kept"]) >= 52,
    "4 context >= 33 wrong <= 6, misspelt >= 32": cx[0] >= 33 and s14["context"]["other_chunks_returned"] <= 6 and cm[0] >= 32,
    "5 news after ads >= 6/8": na14 >= 6,
    "6 ads-only windows with news <= 3/11": ao14 <= 3,
    "7 adverts written as news": adv14 <= max(1.5 * adv13, adv13 + 15),
    "8 tokens/card <= 1.05 x v13": t14 <= 1.05 * t13,
}
table = {
    "tune40 topics": (s13["topics_findable"], s14["topics_findable"]),
    "tune40 names": (s13["names_in_english"], s14["names_in_english"]),
    "tune40 numbers": (s13["numbers_kept"], s14["numbers_kept"]),
    "tune40 context (wrong)": (f'{s13["context"]["relevant_found"]} ({s13["context"]["other_chunks_returned"]})',
                               f'{s14["context"]["relevant_found"]} ({s14["context"]["other_chunks_returned"]})'),
    "tune40 misspelt (wrong)": (f'{s13["misspelt"]["relevant_found"]} ({s13["misspelt"]["other_chunks_returned"]})',
                                f'{s14["misspelt"]["relevant_found"]} ({s14["misspelt"]["other_chunks_returned"]})'),
    "tune40 out tokens/card": (round(t13), round(t14)),
    "ad windows: news after ads found /8": (na13, na14),
    "ad windows: ads-only given news /11": (ao13, ao14),
    "ad windows: news entries": (n13, n14),
    "ad windows: news entries that describe an advert": (adv13, adv14),
    "ad windows: ad items with a summary": (adsum13, adsum14),
    "ad windows: out tokens/card": (round(t13a), round(t14a)),
}
for k, (a, b) in table.items():
    print(f"{k:50s} v13 {str(a):18s} v14 {b}")
for k, ok in rules.items():
    print(("PASS " if ok else "FAIL ") + k)
winner = "v14" if all(rules.values()) else "v13"
print("winner:", winner)
json.dump({"winner": winner, "rules": rules, "table": table, "windows": len(ids), "v14_cards": len(c14)},
          open(f"{D}/v14_verdict.json", "w"), indent=1)
