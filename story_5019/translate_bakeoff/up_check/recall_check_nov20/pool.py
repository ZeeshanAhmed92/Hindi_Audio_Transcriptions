import json,re,collections,sys
meta=json.load(open('/home/mediaplanet/.cache/translate_bakeoff/clips_nov14/stories/index_ctx/meta.json'))
S={s['id']:s for s in meta}
byslot=collections.defaultdict(list)
for s in meta: byslot[s['slot']].append(s)
rows=json.load(open('db_chunks.json'))
sets=json.load(open('sets.json'))
def ov(a0,a1,b0,b1): return max(0.0,min(a1,b1)-max(a0,b0))
def stories_of(slot,s,e,mn=3.0): return {x['id'] for x in byslot.get(slot,[]) if ov(s,e,x['start_sec'],x['end_sec'])>=mn}
q=sys.argv[1]
if q=='u19':
    key='under 19 Asia cup'
    chunk_re=r'एशिया\s*कप|asia\s*cup|ഏഷ്യ\s*കപ്പ|અંડર|अंडर[\s-]*(19|नाइनटीन|उन्नीस)|under[\s-]*(19|nineteen)|\bU[\s-]?19\b'
    story_re=r'asia\s*cup|under[\s-]*19|\bU[\s-]?19\b|under[\s-]*nineteen'
else:
    key='hindu vote'
    chunk_re=r'(हिंदू|हिन्दू|हिंदुओं|हिन्दुओं|hindu|ഹിന്ദു)'
    story_re=r'hindu'
st=sets[key]
s5=set(st['d'])|set(st['c'])
kw_chunks=[r for r in rows if re.search(chunk_re,r['text'],re.I)]
kw_st=set().union(*[stories_of(r['slot'],r['s'],r['e']) for r in kw_chunks])
txt_st={s['id'] for s in meta if re.search(story_re,s['text'],re.I)}
pool=s5|set(st['pw'])|set(st['pr'])|kw_st|txt_st
print(key,'pool',len(pool),'= 5019',len(s5),'prod',len(set(st['pw'])|set(st['pr'])),'kw-chunk stories',len(kw_st),'story-text kw',len(txt_st))
# chunk text per story
chunks_of=collections.defaultdict(list)
for r in rows:
    for sid in stories_of(r['slot'],r['s'],r['e']): chunks_of[sid].append(r)
out=[]
for sid in sorted(pool, key=lambda i:(S[i]['start'],S[i]['channel'])):
    s=S[sid]
    src=[]
    if sid in st['d']: src.append('5019D')
    if sid in st['c']: src.append('5019C')
    if sid in st['pw']: src.append('PW')
    if sid in st['pr']: src.append('PR')
    if sid in kw_st: src.append('kwchunk')
    if sid in txt_st: src.append('kwtext')
    out.append(dict(id=sid,src=src,ch=s['channel'],start=s['start'],type=s['type'],lang=s['lang'],text=s['text'],context=s.get('context',''),
        hin=' | '.join(c['text'] for c in sorted(chunks_of[sid],key=lambda c:c['s']))[:1500]))
json.dump(out,open(f'pool_{q}.json','w'),ensure_ascii=False,indent=0)
print(collections.Counter(tuple(o['src']) for o in out).most_common(30))
