import json,re,collections
meta=json.load(open('/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx/meta.json'))
S={s['id']:s for s in meta}
byslot=collections.defaultdict(list)
for s in meta: byslot[s['slot']].append(s)
rows=json.load(open('db_chunks.json'))
pool=json.load(open('pool_u19.json'))
chunk_re=r'एशिया\s*कप|asia\s*cup|ഏഷ്യ\s*കപ്പ|अंडर[\s-]*(19|नाइनटीन|उन्नीस)|under[\s-]*(19|nineteen)|\bU[\s-]?19\b'
# story that contains the keyword hit's estimated time
hit=collections.Counter()
for r in rows:
    L=max(1,len(r['text']))
    for m in re.finditer(chunk_re,r['text'],re.I):
        t=r['s']+(r['e']-r['s'])*m.start()/L
        for x in byslot.get(r['slot'],[]):
            if x['start_sec']-4<=t<=x['end_sec']+4: hit[x['id']]+=1
story_re=r'asia\s*cup|under[\s-]*19|\bU[\s-]?19\b|under[\s-]*nineteen'
n=0
for o in pool:
    s=S[o['id']]
    o['kwhit']=hit[o['id']]
    o['kwtext']=bool(re.search(story_re,s['text'],re.I))
print('stories with positional keyword hit',sum(1 for o in pool if o['kwhit']),'with text kw',sum(o['kwtext'] for o in pool),
      'either',sum(1 for o in pool if o['kwhit'] or o['kwtext']))
json.dump(pool,open('pool_u19.json','w'),ensure_ascii=False,indent=0)
# write a reading file: every pool story with either signal OR returned by a system
with open('read_u19.txt','w') as f:
    for o in pool:
        sys5=[x for x in o['src'] if x in('5019D','5019C','PW','PR')]
        if not (o['kwhit'] or o['kwtext'] or sys5): continue
        f.write(f"### {o['id']} [{','.join(sys5) or '-'}] kwhit={o['kwhit']} kwtext={int(o['kwtext'])} {o['ch']} {o['start']} {o['type']} {o['lang']}\n")
        f.write(f"  EN: {o['text'][:600]}\n  CTX: {o['context']}\n\n")
