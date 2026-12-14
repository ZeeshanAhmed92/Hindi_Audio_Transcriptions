"""Score card sets on the 40 hand-labelled tuning chunks of 31 Oct 22-23 (tune40_labels.jsonl: 173 topics, 662 names,
labelled from the transcripts without seeing any card; user 2026-11-02: "my end goal is to retrieve all related chunks
against my query ... matching should be on context basis ... if i write right word and have misspel in card summary or
transcript and vice versa i should retrieve that results").
   python score_tune40.py <tag>=<cards jsonl>[+<cards jsonl>] ...      (bge-reranker-v2-m3; RR_DEVICE=cuda for GPU, fp16)
Per card set:
  topics  - share of labelled topics whose chunk has a card entry the reranker passes (p >= .10, the live pass mark)
            with the topic description as the question
  names   - share of labelled names found in the card's English text (word-level fuzzy match >= .85)
  numbers - share of labelled figures (amounts, discounts, counts, dates) found in the chunk's card
  context - CONTEXT queries (name + topic, written from the labels, with their relevant chunks): relevant chunks found
            (any entry p >= .10) and other chunks wrongly returned, over all 40 chunks' entries
  misspelt- the same queries with the names misspelt
Entries = non-ad items; text = about + names + names as said + keywords (v4-v7 people/organisations/places count as names)."""
import difflib, json, re, sys, collections
import numpy as np

D = "/home/mediaplanet/.cache/five_min_cards"
PASS = 0.10
LAB = [json.loads(l) for l in open(f"{D}/tune40_labels.jsonl")]
IDS = [d["id"] for d in LAB]

# name + topic questions; relevant chunks taken from the labels (a chunk is relevant when it reports that context)
CONTEXT = [
    ("Rahul Gandhi on the protest against the Election Commission", "Rahul Gandhi on the protest against the Elecshun Comission",
     ["285589732_01", "285588488_07"]),
    ("impeachment motion against chief election commissioner Gyanesh Kumar", "impeachment motion against chief election commissioner Gyanes Kumaar",
     ["285587992_04", "285588488_07", "285588566_04"]),
    ("Keshav Prasad Maurya attacks Akhilesh Yadav over goondaism", "Keshav Prasad Mourya attacks Akilesh Yadav over goondaism",
     ["285589732_01"]),
    ("Vande Bharat sleeper train", "Vande Bharath sleeper train", ["285589954_07", "285589732_01", "285589769_01"]),
    ("discount on diamond jewellery", "discount on dimond jewelery", ["285589954_07"]),
    ("Air Marshal Ashutosh Dixit takes over as Air Force chief", "Air Marshal Ashutosh Dixith takes over as Air Force chief",
     ["285587992_04", "285585385_04"]),
    ("human egg trafficking racket in Hyderabad", "human egg trafficking racket in Hydrabad", ["285586680_07"]),
    ("Suvendu Adhikari reopens cases of Left Front violence", "Shubhendu Adhikary reopens cases of Left Front violence", ["285588566_04"]),
    ("Mugdha Deshmukh found dead near Pune", "Mugda Deshmuk found dead near Pune", ["285586054_07"]),
    ("YouTuber Rajan Joseph attacked at Adoor police station", "YouTuber Rajan Josef attacked at Adur police station", ["285584970_07"]),
    ("Lula wins Brazil presidential election", "Lulla wins Brazil presidential election", ["285587656_01"]),
    ("Flavio Bolsonaro flees Brazil", "Flavio Bolsanaro flees Brazil", ["285587656_01"]),
    ("Amit Shah praises Yogi Adityanath model in Lucknow", "Amit Sha praises Yogi Adityanth model in Lucknow", ["285586496_07"]),
    ("anger over new UGC rules", "anger over new U G C rules", ["285586496_07", "285587806_07"]),
    ("cyclone warning for Tamil Nadu ports", "cyclone warning for Tamilnadu ports", ["285585385_04"]),
    ("gold price falls in Chennai", "gold prise falls in Chennai", ["285585385_04"]),
    ("Hasan Mushrif accuses Satej Patil of casteist campaign in Gokul election", "Hasan Mushriff accuses Satej Patel of casteist campaign in Gokul election",
     ["285587297_07"]),
    ("Raju Shetti sugarcane price agitation", "Raju Shetty sugar cane price agitation", ["285587223_01"]),
    ("ISRO launches NavIC navigation satellite", "ISRO launches Navik navigation satellite", ["285585941_01"]),
    ("Italy nationwide strike over wages and inflation", "Itly nationwide strike over wages and inflation", ["285584481_01"]),
    ("US midterm elections impact on India", "US mid term elections impact on India", ["285589471_01"]),
    ("Pentagon Fortress plan for military bases", "Pentagon Fortres plan for military bases", ["285589056_07"]),
    ("Devendra Fadnavis completes 12 years as chief minister", "Devendra Phadnavis completes 12 years as chief minister", ["285587223_01"]),
    ("PHP vulnerability cyber attacks on banks", "PHP vulnerabilty cyber attacks on banks", ["285588904_04"]),
    ("Manoj Bajpayee on abusive dialogues", "Manoj Bajpai on abusive dialogues", ["285590104_04"]),
    ("girl attacked with electric saw in school", "girl attacked with electric saw in scool", ["285590760_04"]),
    ("Pacific golden plover sighted in Corbett", "Pacific golden plower sighted in Corbet", ["285589732_04"]),
    ("MEMU train services launched in Varanasi", "MEMU train services launched in Varanasi Banaras", ["285589769_01"]),
    ("Trent share price target", "Trent share prise target", ["285589395_07"]),
    ("Ranbir Kapoor Ramayana release", "Ranbeer Kapoor Ramayan release", ["285590760_07"]),
]


def load(spec):
    cards = {}
    for f in spec.split("+"):
        for l in open(f):
            r = json.loads(l)
            if r["id"] in IDS and (r["id"] not in cards or (not r["card"].get("error") and r.get("finish") != "length")):
                cards[r["id"]] = r
    out = {}
    for i in IDS:
        r = cards.get(i)
        its = [x for x in (r["card"].get("items", []) if r and not r["card"].get("error") else []) if isinstance(x, dict) and not x.get("ad")]
        out[i] = [entry_text(x) for x in its]
    return out, sum(1 for i in IDS if i in cards)


def entry_text(x):
    j = lambda k: [s for s in (x.get(k) or []) if isinstance(s, str)] if isinstance(x.get(k), list) else ([x[k]] if isinstance(x.get(k), str) and x[k] else [])
    names = j("names") + j("people") + j("organisations") + j("places")
    return (f"{x.get('about') or ''} Names: {', '.join(names)}. As said: {', '.join(j('names_as_said'))}. "
            f"Keywords: {', '.join(j('keywords'))}.")


def name_found(name, text_words, text_low):
    n = name.lower()
    if n in text_low:
        return True
    toks = re.findall(r"[a-z0-9]+", n)
    if not toks:
        return False
    hit = 0
    for t in toks:
        if t in text_words or any(difflib.SequenceMatcher(None, t, w).ratio() >= 0.85 for w in text_words if abs(len(w) - len(t)) <= 2):
            hit += 1
    return hit == len(toks)


WORDS = {"lakh": 1e5, "crore": 1e7, "million": 1e6, "thousand": 1e3}


def card_numbers(text):
    """Numbers in the card text, also expanded from Indian units (2 crore -> 20000000)."""
    t = text.lower().replace(",", "")
    out = set(re.findall(r"\d+(?:\.\d+)?", t))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(lakh|crore|million|thousand)", t):
        v = float(m.group(1)) * WORDS[m.group(2)]; out.add(str(int(v)) if v == int(v) else str(v))
    return out


def label_number(n):
    m = re.match(r"(\d+(?:\.\d+)?)", n.lower().replace(",", "").replace("%", ""))
    return m.group(1) if m else None


def main():
    from sentence_transformers import CrossEncoder
    import torch
    torch.set_num_threads(8)
    dev = __import__("os").environ.get("RR_DEVICE", "cpu")
    rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=256)
    if dev.startswith("cuda"):
        rr.model.half()                 # beside production ASR: fp16, ~2 GB
    score = lambda pairs: rr.predict(pairs, batch_size=32, activation_fn=torch.nn.Sigmoid(), show_progress_bar=False) if pairs else np.array([])
    res = {}
    for spec in sys.argv[1:]:
        tag, files = spec.split("=", 1)
        E, have = load(files)
        # topics
        pairs, idx = [], []
        for d in LAB:
            for k, t in enumerate(d["topics"]):
                for e in E[d["id"]]:
                    pairs.append((t["t"], e)); idx.append((d["id"], k))
        p = score(pairs); best = collections.defaultdict(float)
        for (i, k), s in zip(idx, p):
            best[(i, k)] = max(best[(i, k)], float(s))
        tot = sum(len(d["topics"]) for d in LAB)
        found = sum(1 for d in LAB for k in range(len(d["topics"])) if best[(d["id"], k)] >= PASS)
        by_type = collections.defaultdict(lambda: [0, 0])
        for d in LAB:
            ty = "roundup" if "roundup" in d["type"] else "report/interview" if d["type"].split("+")[0] in ("report", "interview") else "mixed"
            for k in range(len(d["topics"])):
                by_type[ty][0] += best[(d["id"], k)] >= PASS; by_type[ty][1] += 1
        # names
        nt = nf = 0
        for d in LAB:
            low = " ".join(E[d["id"]]).lower(); words = set(re.findall(r"[a-z0-9]+", low))
            for t in d["topics"]:
                for n in t["names"]:
                    nt += 1; nf += name_found(n, words, low)
        # numbers: labelled figures (amounts, discounts, counts, dates) that survive in the chunk's card
        ut = uh = 0
        for d in LAB:
            nums_have = card_numbers(" ".join(E[d["id"]]))
            for t in d["topics"]:
                for n in filter(None, map(label_number, t["nums"])):
                    ut += 1; uh += n in nums_have
        # context + misspelt
        allE = [(i, e) for i in IDS for e in E[i]]
        ctx = {}
        for mode, qi in (("context", 0), ("misspelt", 1)):
            pairs = [(q[qi], e) for q in CONTEXT for _, e in allE]
            p = score(pairs).reshape(len(CONTEXT), len(allE)) if allE else np.zeros((len(CONTEXT), 0))
            rel_tot = rel_found = wrong = 0
            for qn, q in enumerate(CONTEXT):
                hit = {allE[j][0] for j in range(len(allE)) if p[qn, j] >= PASS}
                rel_tot += len(q[2]); rel_found += len(hit & set(q[2])); wrong += len(hit - set(q[2]))
            ctx[mode] = {"relevant_found": f"{rel_found}/{rel_tot}", "recall": round(rel_found / rel_tot, 3), "other_chunks_returned": wrong}
        res[tag] = {"chunks_with_card": have, "entries": sum(len(v) for v in E.values()),
                    "topics_findable": f"{found}/{tot} = {found / tot:.1%}",
                    "by_type": {k: f"{a}/{b} = {a / b:.0%}" for k, (a, b) in by_type.items()},
                    "names_in_english": f"{nf}/{nt} = {nf / nt:.1%}", "numbers_kept": f"{uh}/{ut} = {uh / ut:.0%}", **ctx}
        print(tag, json.dumps(res[tag]), flush=True)
    json.dump(res, open(f"{D}/score_tune40.json", "w"), indent=1)


if __name__ == "__main__":
    main()
