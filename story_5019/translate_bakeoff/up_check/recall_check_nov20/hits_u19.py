import json,re,collections
meta=json.load(open('/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx/meta.json'))
byslot=collections.defaultdict(list)
for s in meta: byslot[s['slot']].append(s)
rows=json.load(open('db_chunks.json'))
sets=json.load(open('sets.json'))['under 19 Asia cup']
s5=set(sets['d'])|set(sets['c'])
chunk_re=r'एशिया\s*कप|asia\s*cup|ഏഷ്യ\s*കപ്പ|अंडर[\s-]*(19|नाइनटीन|उन्नीस)|under[\s-]*(19|nineteen)|\bU[\s-]?19\b'
story_re=r'asia\s*cup|under[\s-]*19|\bU[\s-]?19\b|under[\s-]*nineteen'
kwstory={s['id'] for s in meta if re.search(story_re,s['text'],re.I)}
# prod chunk ids found
P=json.load(open('prod_under_19_Asia_cup.json'))['rows']
pband={(r['slot_id'],round(r['start_sec'],2)):r['match_band'] for r in P}
hits=[]
for r in rows:
    L=max(1,len(r['text'])); ms=list(re.finditer(chunk_re,r['text'],re.I))
    if not ms: continue
    t=r['s']+(r['e']-r['s'])*ms[0].start()/L
    near=[x for x in byslot[r['slot']] if x['start_sec']-60<=t<=x['end_sec']+60]
    kwn=[x['id'] for x in near if x['id'] in kwstory]
    f5=[x for x in kwn if x in s5]
    hits.append(dict(ch=r['ch'],air=r['air'],slot=r['slot'],s=r['s'],t=t,text=r['text'],kw_story=kwn,in5019=f5,
                     prod=pband.get((r['slot'],round(r['s'],2)))))
print('chunks with U19/Asia Cup words',len(hits))
nokw=[h for h in hits if not h['kw_story']]
print('  with an English story saying the words within 60 s:',len(hits)-len(nokw),' without:',len(nokw))
print('  prod found these chunks:',collections.Counter(h['prod'] for h in hits))
json.dump(hits,open('hits_u19.json','w'),ensure_ascii=False)
for h in nokw:
    m=re.search(chunk_re,h['text'],re.I); i=m.start()
    print('--',h['ch'],h['air'],'prod',h['prod'],'…',h['text'][max(0,i-120):i+150].replace('\n',' '))
