import json, collections, sys
meta=json.load(open('/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx/meta.json'))
S={s['id']:s for s in meta}
byslot=collections.defaultdict(list)
for s in meta: byslot[s['slot']].append(s)
def ov(a0,a1,b0,b1): return max(0.0,min(a1,b1)-max(a0,b0))
def best_story(slot,s,e):
    c=[(ov(s,e,x['start_sec'],x['end_sec']),x['id']) for x in byslot.get(slot,[])]
    c=[t for t in c if t[0]>0]
    return max(c)[1] if c else None
def all_stories(slot,s,e,mn=3.0):
    return {x['id'] for x in byslot.get(slot,[]) if ov(s,e,x['start_sec'],x['end_sec'])>=mn}
out={}
for q,f5,fp in [('under 19 Asia cup','Stories_on_under_19_Asia_cup','prod_under_19_Asia_cup.json'),
                ('hindu vote','Stories_on_hindu_vote','prod_hindu_vote.json')]:
    D=[r for r in json.load(open(f's5019_{f5}_b6.json'))['rows']]
    C=[r for r in json.load(open(f's5019_{f5}_b7.json'))['rows']]
    P=[r for r in json.load(open(fp))['rows'] if r['slot_id'] in byslot]
    d={r['story_id'] for r in D}; c={r['story_id'] for r in C}
    pw=[r for r in P if r['match_band']<=3]; pr=[r for r in P if r['match_band']>=4]
    pw_best={best_story(r['slot_id'],r['start_sec'],r['end_sec']) for r in pw}-{None}
    pr_best={best_story(r['slot_id'],r['start_sec'],r['end_sec']) for r in pr}-{None}
    pw_any=set().union(*[all_stories(r['slot_id'],r['start_sec'],r['end_sec']) for r in pw]) if pw else set()
    pr_any=set().union(*[all_stories(r['slot_id'],r['start_sec'],r['end_sec']) for r in pr]) if pr else set()
    s5=d|c
    print(f'== {q}')
    print(f' 5019: Direct {len(d)} stories, Context {len(c)} -> {len(s5)} stories, {len({S[i]["channel"] for i in s5})} channels')
    print(f' prod in same hours/channels: word tabs {len(pw)} chunks -> {len(pw_best)} stories ({len({r["channel_slug"] for r in pw})} ch); related tabs {len(pr)} chunks -> {len(pr_best)} stories')
    print(f'   prod bands: {dict(collections.Counter(r["match_band"] for r in P))}')
    pall=pw_best|pr_best; pany=pw_any|pr_any
    print(f' 5019 stories also touched by prod word tabs: {len(s5 & pw_any)} / {len(s5)};  by word+related: {len(s5 & pany)}')
    print(f' prod word-tab stories also in 5019: {len(pw_best & s5)} / {len(pw_best)};  prod related-tab stories in 5019: {len(pr_best & s5)} / {len(pr_best)}')
    only5=s5-pany; onlyp_w=pw_best-s5; onlyp_r=pr_best-s5-pw_best
    print(f' ONLY 5019 (prod none): {len(only5)};  ONLY prod word tabs: {len(onlyp_w)};  ONLY prod related tabs: {len(onlyp_r)}')
    out[q]=dict(d=sorted(d),c=sorted(c),pw=sorted(pw_best),pr=sorted(pr_best),only5=sorted(only5),onlyp_w=sorted(onlyp_w),onlyp_r=sorted(onlyp_r),
               pw_rows=[(r['match_band'],r['slot_id'],r['start_sec'],r['end_sec'],r['channel_slug'],r['air_time'],r['text']) for r in pw],
               pr_rows=[(r['match_band'],r['slot_id'],r['start_sec'],r['end_sec'],r['channel_slug'],r['air_time'],r['text']) for r in pr])
json.dump(out,open('sets.json','w'),ensure_ascii=False)
