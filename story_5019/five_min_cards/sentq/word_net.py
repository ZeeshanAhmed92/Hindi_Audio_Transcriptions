"""Second net for the card search: the question's words and their sound-alikes in the TRANSCRIPTS (user 2026-11-02:
"run a word and sound-alike search on the transcripts as a second net"). It catches what no card entry holds -- a
headline the card dropped, a name the card spelled wrong (C.S. Thomas for Ciza Thomas) -- and spellings either side may
get wrong (kapil / kapal / कपिल). No model: phoneme.py (the live search's own phonetic keys) maps a typed English word to
every spelling in any script that sounds like it.
  - every transcript word is keyed once at start (key1 = coarse phonetic key, skeleton = the consonants);
  - a question word matches the transcript words with its key1, or with its skeleton (3+ consonants) within a
    phonetic distance (kapil ~ kapal 0.6, kapil ~ couple 1.6 -> not);
  - only RARE question words (in <= DF_MAX of the windows: names, specific terms) select windows; common ones (india,
    train, rahul on a day he leads every bulletin) and words no transcript has are left to the cards and the reranker;
  - a window qualifies when it holds at least 40% of the rare words' weight (idf); two question words that stand
    side by side (a name: kapil dev) count only where they also stand within NEAR words of each other;
  - candidates come best first with a snippet around the hit for the reranker to read.
    python word_net.py <windows json> "question" ...      (prints candidates, no reranker)"""
import bisect, collections, math, os, re, sys, time, unicodedata
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions"))
import phoneme as ph  # noqa: E402

DF_MAX, NEAR, SNIP = 0.05, 4, 25          # rare = in <= 5% of windows; name words within 4 words; +-25 words of snippet
COMMON_TOKEN = 0.01                        # a transcript word in > 1% of windows is an ordinary word
STOP = set("""a an the of in on at for to and or is are was were be been by with from about after before during why what
how many much did does do will not no has have had says said say who whom when which that this these those it its as into
over under than then there their they them he she his her him we our you your i me my anything something everything news
latest update updates report reports story stories show tell give find all any some more most also just only very can
could would should may might must new old today yesterday tomorrow""".split())
LINE = re.compile(r"\[(\d+):(\d\d)\] ?(.*)")
# Names-first (user 2026-11-03 19:55 "do it", after namesfirst_test.py: 2 of the 13 labelled chunks the cards missed vs 0,
# no wrong labelled chunk, 128 chunks returned vs 49 and on-topic in a 40-row read). The 40%-of-rare-weight rule could
# not fire on an Indian-language chunk: the question's topic words are English and only its names sound alike there.
#   - a window also qualifies with half the weight of the question's rare NAME words (not in the English word list);
#   - sound keys: v ~ b/bh (Suvendu শুভেন্দু, Vande बंदे), ज्ञ ~ gy (Gyanesh ज्ञानेश);
#   - an abbreviation typed in capitals or as spaced letters (UGC, U G C) also sounds as its letter names (यूजीसी);
#   - more stop words (against, amid, ...).   WORDNET_NAMES_FIRST=0 = the rules before.
NAMES_FIRST = os.environ.get("WORDNET_NAMES_FIRST", "1") == "1"
DICT = ({w.strip() for w in open("/usr/share/dict/words") if re.fullmatch(r"[a-z]+", w.strip())}
        if NAMES_FIRST and os.path.exists("/usr/share/dict/words") else set())
LETTER = dict(zip("abcdefghijklmnopqrstuvwxyz",
                  "e bi si di i ef ji ech ai je ke el em en o pi kyu ar es ti yu vi dablyu eks vai zed".split()))
# Round 2 (user 2026-11-03 20:15 "do it" + "i searched Piyush Goel joined pad Yatra ... didnt return anything from 31 oct
# abp news"), WORDNET_V2 / WordNet(v2=...):
#   - y left out of the lookup key, and a typed name with two vowels side by side also read with a y between them:
#     Goel ~ गोयल (Goyal); the phonetic distance still decides;
#   - a typed name (not in the word list) may match a COMMON transcript word up to distance NAME_COMMON_D: শুভেন্দু is in
#     > 1% of windows (he is CM), so only near-exact sounds counted and "Suvendu" (.60 away) never matched;
#     -- but only while the word stays rare: yatra would match यात्रा ("journey") everywhere, so then the strict match;
#   - two question words written apart also count joined when the transcript has the joined word (pad yatra ~ पदयात्रा)
#     and one of them is common on its own (pad); two rare words (Piyush Goel) are a name and stay apart;
#   - up to SNIPS snippets per window, around different hits (names first): the reranker keeps the best -- the first
#     hit can sit in an ad (Shubhendu, News18 Bangla).
V2 = os.environ.get("WORDNET_V2", "0") == "1"
# Any word (user 2026-11-03 20:30: "i dont want any query based fixes, i want in general / if it was first failed for
# goel then why didnt search for piyush"): every rare question word searches on its own -- a window with ANY of them is a
# candidate (no 40% / names-half rule), best first by the weight it holds, and the reranker reads a snippet around each
# of up to SNIPS different hits and decides. WORDNET_ANY_WORD / WordNet(any_word=...).
ANY_WORD = os.environ.get("WORDNET_ANY_WORD", "0") == "1"
NAME_COMMON_D, SNIPS = 0.6, 3
if NAMES_FIRST:
    STOP |= set("against amid amidst despite between among across through without within toward towards upon via near "
                "regarding concerning following".split())


_LOOSE = {"c": "s", "j": "s", "z": "s"}


def loose(p, v2=False):
    """The consonant skeleton with c / j / s / z as one sound (Ciza is सिसा in one script, സിസ in another)."""
    out = []
    for c in ph.skeleton(p):
        c = _LOOSE.get(c, c)
        if not out or out[-1] != c:
            out.append(c)
    s = "".join(out)
    if NAMES_FIRST:
        s = s.replace("v", "p")                    # v ~ b ~ bh (b and bh are p in the skeleton)
        if s.startswith("kyn"):                    # gy-n ~ ज्ञ (j-ny, s-n here)
            s = "sn" + s[3:]
    if v2:                                         # Goel ~ Goyal: y out of the key
        s = re.sub(r"(.)\1+", r"\1", s.replace("y", ""))
    return s


def abbreviations(question):
    """{abbreviation: its letter names} for words typed in capitals (UGC) or as spaced letters (U G C)."""
    out = {}
    for m in re.finditer(r"\b(?:[A-Z]{2,5}|(?:[A-Za-z] ){1,4}[A-Za-z])\b", question):
        ab = m.group(0).replace(" ", "").lower()
        if ab not in DICT or m.group(0).isupper():
            out[ab] = "".join(LETTER[c] for c in ab)
    return out


def clean(tok):
    """A word without the punctuation around it (unicodedata P/S: \\W would also eat Indic vowel signs)."""
    s, e = 0, len(tok)
    while s < e and unicodedata.category(tok[s])[0] in "PS":
        s += 1
    while e > s and unicodedata.category(tok[e - 1])[0] in "PS":
        e -= 1
    return tok[s:e].lower()


class WordNet:
    def __init__(self, windows, v2=None, any_word=None):
        t0 = time.time()
        self.v2 = V2 if v2 is None else v2
        self.any_word = ANY_WORD if any_word is None else any_word
        self.W = windows; self.N = len(windows)
        self.tid, self.toks, self.seq = {}, [], []
        post = collections.defaultdict(set)
        for wi, w in enumerate(windows):
            seq = []
            for line in w["lines"].split("\n"):
                m = LINE.match(line)
                if not m:
                    continue
                sec = int(m.group(1)) * 60 + int(m.group(2))
                for raw in m.group(3).split():
                    t = clean(raw)
                    if len(t) < 2 or t.isdigit():
                        continue
                    i = self.tid.get(t)
                    if i is None:
                        i = self.tid[t] = len(self.toks); self.toks.append(t)
                    seq.append((i, sec, raw)); post[i].add(wi)
            self.seq.append(seq)
        self.post = [np.fromiter(sorted(post[i]), dtype=np.int32) for i in range(len(self.toks))]
        self.phon, self.lk = [], collections.defaultdict(list)
        for i, t in enumerate(self.toks):
            p = ph.phones(t); self.phon.append(p)
            if p:
                self.lk[loose(p, self.v2)].append(i)
        self.lkeys = sorted(self.lk)
        self._sp = {}
        self.build_s = round(time.time() - t0, 1)

    def spellings(self, word, relax=True):
        """{transcript word id: phonetic distance} for every transcript word that sounds like `word`: the same loose
        consonants (a case ending may add two), then the weighted phonetic distance, whole word or the word plus an
        ending (prefix), within LIM. Calibrated 2026-11-02 on 23 true / 15 false pairs: true ciza~സിസ .30,
        kapil~kapal .60, nawrocki~નવરોખી .50, varmora~વરમુરાએ .73 (prefix); false azam~jam .55, kapil~काबिल .45 are
        left to the reranker; kapil~couple 1.45, varmora~warmer .95 are out."""
        if (word, relax) in self._sp:
            return self._sp[word, relax]
        out = {}
        typed_name = self.v2 and word not in DICT
        forms = [word]
        if typed_name and re.search(r"[aeiou][aeiou]", word):   # Goel ~ Goyal (गोयल): a y between two vowels
            forms.append(re.sub(r"([aeiou])(?=[aeiou])", r"\1y", word))
        for r in [r for f in forms for r in ph.readings(f)]:
            q = loose(r, self.v2); n = len(r)
            lim = 0.4 if n < 4 else 0.65 if n < 6 else 0.8
            lo = bisect.bisect_left(self.lkeys, q)
            for key in self.lkeys[lo:]:
                if not key.startswith(q):
                    break
                if len(key) > len(q) + 2:
                    continue
                for i in self.lk[key]:
                    p = self.phon[i]
                    if len(p) > n + 6 or len(p) < n - 2:
                        continue
                    d = ph.distance(r, p)
                    if d > lim and len(p) > n:
                        d = ph.distance(r, p, prefix=True)
                    # a word in more than 1% of the windows is an ordinary word (तुमसे, dangerous), not a spelling of a
                    # name: only a near-exact sound counts there
                    d = round(d, 2)                # 0.6000000000000001 is 0.60
                    if d <= lim and d < out.get(i, 9) and (d <= 0.15 or len(self.post[i]) <= COMMON_TOKEN * self.N
                                                           or (relax and typed_name and d <= NAME_COMMON_D)):
                        out[i] = round(d, 2)
        self._sp[word, relax] = out
        return out

    def candidates(self, question):
        """(candidates best first, info). A candidate: window index, score, hit second, snippet, words matched."""
        t0 = time.time()
        ab = abbreviations(question) if NAMES_FIRST else {}
        for k in ab:                               # "U G C" -> "ugc", one word
            question = re.sub(r"\b" + r" ?".join(k) + r"\b", k, question, flags=re.I)
        words = [w for w in re.findall(r"[a-z]+", question.lower()) if w not in STOP and len(w) >= 3]
        an = []
        for k, w in enumerate(words):
            sp = self.spellings(w)
            if w in ab:
                sp = dict(sp)
                for i, d in self.spellings(ab[w]).items():
                    sp[i] = min(d, sp.get(i, 9))
            wins = set()
            for i in sp:
                wins.update(self.post[i].tolist())
            if self.v2 and len(wins) > DF_MAX * self.N and w not in DICT and w not in ab:
                # the looser name match made it common (yatra ~ यात्रा "journey", goel ~ ગયેલ "gone"): strict match
                sp = self.spellings(w, relax=False); wins = set()
                for i in sp:
                    wins.update(self.post[i].tolist())
            an.append({"word": w, "pos": k, "sp": sp, "wins": wins, "df": len(wins) / self.N,
                       "name": NAMES_FIRST and (w not in DICT or w in ab)})
        if self.v2:                                # pad yatra -> padyatra, when the transcripts have it
            toks = re.findall(r"[a-z]+", question.lower())
            df = {x["word"]: x["df"] for x in an}
            for k, (a, b) in enumerate(zip(toks, toks[1:])):
                if a in STOP or b in STOP or len(a + b) < 6 or a + b in words:
                    continue
                if df.get(a, 1) <= DF_MAX and df.get(b, 1) <= DF_MAX:
                    continue                       # two rare words (piyush goel) are a name, not a split word
                sp = self.spellings(a + b)
                if sp:
                    wins = set()
                    for i in sp:
                        wins.update(self.post[i].tolist())
                    an.append({"word": a + b, "pos": 1000 + k, "sp": sp, "wins": wins, "df": len(wins) / self.N,
                               "name": a + b not in DICT})
        rare = [a for a in an if 0 < a["df"] <= DF_MAX]
        info = {"words": [{"word": a["word"], "spellings": len(a["sp"]), "windows": len(a["wins"]),
                           "use": "rare" if a in rare else ("not in transcripts" if not a["wins"] else "common")}
                          for a in an]}
        if not rare:
            info["secs"] = round(time.time() - t0, 3)
            return [], info
        for a in rare:
            a["w"] = math.log(self.N / len(a["wins"]))
        total = sum(a["w"] for a in rare)
        names = [a for a in rare if a["name"]]; ntotal = sum(a["w"] for a in names)
        pairs = [(a, b) for a, b in zip(rare, rare[1:]) if b["pos"] == a["pos"] + 1]     # side by side in the question
        hit = set()
        for a in rare:
            hit |= a["wins"]
        out = []
        for wi in hit:
            seq = self.seq[wi]
            pos = {id(a): [k for k, (i, _, _) in enumerate(seq) if i in a["sp"]] for a in rare}
            # each rare word counts by its weight, less for a looser sound (kapal for kapil counts 0.7 of kapil)
            val = lambda a: a["w"] * (1 - min(a["sp"][seq[k][0]] for k in pos[id(a)]) / 2)
            s = sum(val(a) for a in rare if pos[id(a)])
            sn = sum(val(a) for a in names if pos[id(a)])
            for a, b in pairs:                     # a name: both words must also stand near each other here
                if pos[id(a)] and pos[id(b)] and not any(abs(x - y) <= NEAR for x in pos[id(a)] for y in pos[id(b)]):
                    s -= min(a["w"], b["w"])
                    if a["name"] and b["name"]:
                        sn -= min(a["w"], b["w"])
            if not self.any_word and s < 0.4 * total and not (names and sn >= 0.5 * ntotal):
                continue
            best = max(rare, key=lambda a: (bool(pos[id(a)]), a["name"], a["w"]))
            # snippet centres: the best word's first hit; v2: also other hits (names first), SNIP+ words apart
            centres = [pos[id(best)][0]]
            if self.v2 or self.any_word:
                for a in sorted((a for a in rare if pos[id(a)]), key=lambda a: (not a["name"], -a["w"])):
                    for k in pos[id(a)]:
                        if len(centres) < SNIPS and all(abs(k - c) > SNIP for c in centres):
                            centres.append(k)
            snips = []
            for k in centres:
                lo, hi = max(0, k - SNIP), min(len(seq), k + SNIP)
                snips.append({"sec": seq[k][1], "snippet": " ".join(t for _, _, t in seq[lo:hi]),
                              "hl": sorted({seq[j][2] for a in rare for j in pos[id(a)] if lo <= j < hi})})
            out.append({"wi": wi, "score": round(s / total, 3), **snips[0], "snippets": snips,
                        "words": sorted({a["word"] for a in rare if pos[id(a)]})})
        out.sort(key=lambda c: (-c["score"], c["wi"]))
        info["secs"] = round(time.time() - t0, 3)
        return out, info


if __name__ == "__main__":
    import json
    W = json.load(open(sys.argv[1])); wn = WordNet(W)
    print(f"{wn.N} windows, {len(wn.toks)} distinct words, keyed in {wn.build_s} s")
    for q in sys.argv[2:]:
        c, info = wn.candidates(q)
        print(f"== {q!r}: {len(c)} candidate windows in {info['secs']} s | " +
              ", ".join(f"{x['word']}={x['use']}({x['windows']} win, {x['spellings']} sp)" for x in info["words"]))
        for x in c[:4]:
            w = W[x["wi"]]
            print(f"   {x['score']:.2f} {w['channel'][:18]:18s} {w['lang'][:8]:8s} hl={x['hl'][:5]} | {x['snippet'][:110]}")
