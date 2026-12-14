"""Field fill rates of a cards_<tag>.jsonl: share of news items with English people / any English name / names_as_said;
cards that are ad-only; items per card. python fill.py tag [tag ...] [--ids file] (restrict to the ids in another tag)"""
import json, sys
tags = [a for a in sys.argv[1:] if not a.startswith("--")]
ids = None
if "--ids" in sys.argv:
    ids = {json.loads(l)["id"] for l in open(f"cards_{sys.argv[sys.argv.index('--ids') + 1]}.jsonl")}
for t in tags:
    R = [json.loads(l) for l in open(f"cards_{t}.jsonl")]
    if ids is not None:
        R = [r for r in R if r["id"] in ids]
    ok = [r for r in R if not r["card"].get("error")]
    items = [it for r in ok for it in r["card"].get("items", []) if isinstance(it, dict)]
    news = [it for it in items if not it.get("ad")]
    f = lambda k: round(sum(bool(it.get(k)) for it in news) / max(len(news), 1), 3)
    anyname = round(sum(bool(it.get("people") or it.get("organisations") or it.get("places")) for it in news) / max(len(news), 1), 3)
    adonly = sum(all(isinstance(it, dict) and it.get("ad") for it in r["card"].get("items", [])) for r in ok)
    print(json.dumps({"tag": t, "cards": len(R), "ok": len(ok), "news_items": len(news), "ad_items": len(items) - len(news),
                      "items_per_card": round(len(items) / max(len(ok), 1), 2), "ad_only_cards": adonly,
                      "people": f("people"), "orgs": f("organisations"), "places": f("places"), "any_english_name": anyname,
                      "names_as_said": f("names_as_said")}))
