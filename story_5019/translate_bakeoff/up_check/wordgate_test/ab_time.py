import json, sys, time, urllib.parse, urllib.request
def get(q, **kw):
    p = {"q": q, "band": "6", "page_size": "1", **kw}
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:5064/api/dash/search?" + urllib.parse.urlencode(p), timeout=900))
for q in ("Stories on hindu vote", "Stories on under 19 Asia cup", "students protest"):
    for rep in (1, 2):
        qq = q if rep == 1 else q.replace("Stories on ", "stories on ")
        t = time.time(); d = get(qq, wait="1"); c = d["cards"]
        print(f"{sys.argv[1]} {qq[:30]:30} wall {time.time() - t:5.1f} s  rerank {c['secs']['rerank']} s  reread {c.get('context', {}).get('passages_reread')} passages in {c.get('context', {}).get('secs')} s  words {c.get('words', {}).get('secs')} s", flush=True)
