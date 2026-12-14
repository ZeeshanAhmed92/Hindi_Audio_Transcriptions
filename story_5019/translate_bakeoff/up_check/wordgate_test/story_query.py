"""Two query-side helpers for the story engine (user 2026-11-15, after "all stories on UP elections" gave 22 Matches while
"UP elections" gives 284 -- the reranker reads a request frame like "all stories on" literally and every single story
then looks like a poor answer):

clean(q)   drops a REQUEST FRAME at the start of the question -- "all stories on", "news about", "show me reports on",
           "any updates on", "tell me about", "what is the latest on" -- and topic-less nouns at the end ("... stories",
           "... coverage"). General rule, no topic words: a frame is only dropped when a request verb, or a frame noun
           followed by a preposition, is there, and at least one word is left. Questions without a frame are unchanged.

WordNet    second net over the English story passages: a passage (<= ~110 words) that has EVERY content word of the
           question (light plural stemming; ALL-CAPS words matched case-sensitively, so "UP" is not "up"; an
           abbreviation also matches its full forms from the production abbreviation list and the other way round:
           UP <-> Uttar Pradesh, SIR <-> Special Intensive Revision). The reranker does not decide these; it only scores
           them."""
import bisect, collections, json, os, re
import numpy as np

POLITE = {"please", "pls", "plz", "kindly"}
VERBS = {"show", "find", "give", "get", "list", "fetch", "search", "tell", "bring", "display", "pull", "see"}
QUANT = {"all", "any", "every", "the", "recent", "top", "some", "more", "other", "today's", "todays", "today", "relevant",
         "full", "complete", "major", "big", "important", "key", "main"}
NOUNS = {"news", "stories", "story", "report", "reports", "coverage", "update", "updates", "item", "items", "clip", "clips",
         "segment", "segments", "mention", "mentions", "discussion", "discussions", "headline", "headlines", "bulletin",
         "bulletins", "anything", "everything", "something", "information", "info", "details", "results", "videos",
         "video", "latest", "developments"}
PREPS = {"on", "about", "regarding", "of", "for", "around", "concerning", "covering", "re", "over", "from", "in"}
TRAIL = {"stories", "story", "coverage", "updates", "update", "reports", "headlines", "bulletins", "mentions"}
_P = re.compile(r"^[\"'“‘(]+|[\"'”’),.?!:;]+$")


def _w(t): return _P.sub("", t).lower()


def clean(q):
    """-> the question without its request frame (the same string when it has none)."""
    T = q.split(); L = [_w(t) for t in T]; n = len(T); i = 0
    while i < n and L[i] in POLITE: i += 1
    if i + 1 < n and L[i] in ("can", "could", "would", "will") and L[i + 1] == "you": i += 2
    while i < n and L[i] in POLITE: i += 1
    verb = noun = prep = False; j = i
    # "what is / what's / what are the latest (news) on ...", "what's new (on|about|with) ..."
    if j < n and L[j] in ("what", "what's", "whats"):
        k = j + 1
        if k < n and L[j] == "what" and L[k] in ("is", "are"): k += 1
        if k < n and L[k] == "new":
            k += 1
            if k < n and L[k] in ("on", "about", "with", "in"): return " ".join(T[k + 1:]) if k + 1 < n else q
            return q
        while k < n and L[k] in QUANT: k += 1
        if k < n and L[k] in NOUNS:
            while k < n and L[k] in NOUNS: k += 1
            if k < n and (L[k] in PREPS or L[k] == "with"): return " ".join(T[k + 1:]) if k + 1 < n else q
        return q
    if j < n and L[j] in VERBS:
        verb = True; j += 1
        if j < n and L[j] in ("me", "us"): j += 1
        if j < n and L[j] in ("for", "about", "on"): j += 1
    while j < n and L[j] in QUANT: j += 1
    while j < n and L[j] in NOUNS: noun = True; j += 1
    if noun or verb:
        if j < n and L[j] in PREPS: prep = True; j += 1
        elif j + 1 < n and L[j] in ("related", "relating", "pertaining", "linked") and L[j + 1] in ("to", "with"): prep = True; j += 2
        elif j + 2 < n and L[j] == "to" and L[j + 1] == "do" and L[j + 2] == "with": prep = True; j += 3
    if (verb or (noun and prep)) and j < n: T, L = T[j:], L[j:]
    while len(T) > 1 and L[-1] in TRAIL: T, L = T[:-1], L[:-1]
    if all(x in QUANT or x in NOUNS or x in PREPS for x in L): return q          # nothing but frame words left
    return " ".join(T)


STOP = set("""a an the and or but nor of on in at to for from by with about into over under between among against
regarding than as is are was were be been being am do does did done has have had having will would shall should can could
may might must this that these those it its it's they them their there here he she his her him we us our you your i me my
what which who whom whose when where why how all any every each some more most other such no not only own same so too
very just also yet still if then else while during before after above below up down out off again further once both few
s t ll ve re d m o news stories story report reports coverage update updates latest anything everything something
show find give get list tell please related""".split())
_TOK = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
_DOTS = re.compile(r"\b(?:[A-Z]\.\s?){2,}")


def stem(w):
    w = w.lower()
    w = re.sub(r"['’]s$", "", w)
    if len(w) > 4 and w.endswith("ies"): return w[:-3] + "y"
    if len(w) > 4 and (w.endswith("ches") or w.endswith("shes") or w.endswith("sses") or w.endswith("xes") or w.endswith("zes")): return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")): return w[:-1]
    return w


def _caps(text):
    """ALL-CAPS tokens of a text, dotted forms joined (U.P. -> UP)."""
    t = _DOTS.sub(lambda m: m.group(0).replace(".", "").replace(" ", "") + " ", text)
    return {x for x in _TOK.findall(t) if len(x) >= 2 and x.isupper() and any(c.isalpha() for c in x)}


def load_abbr(path=os.path.expanduser("~/Projects/Hindi_Audio_Transcriptions/search_lists/abbreviations.json")):
    """abbreviation (ALL CAPS) -> English full forms, and full form (lower) -> abbreviations."""
    a2f, f2a = collections.defaultdict(set), collections.defaultdict(set)
    try:
        d = json.load(open(path))
        for e in list(d.get("entries", [])) + list(d.get("added_by_hand", [])):
            ab, fu = (e.get("abbr") or "").strip(), (e.get("full") or "").strip()
            if not ab or not fu or not ab.isupper() or not (2 <= len(ab) <= 6) or not fu.isascii() or len(fu.split()) < 2: continue
            a2f[ab].add(fu); f2a[fu.lower()].add(ab)
    except Exception:
        pass
    return a2f, f2a


class WordNet:
    def __init__(self, passages):
        self.n = len(passages); self.STEM, self.CAPS = collections.defaultdict(set), collections.defaultdict(set)
        self.text = [p[1] for p in passages]
        self.story = [p[0] for p in passages]                 # 2026-11-23 word fix: passage -> story (scope=story)
        for i, t in enumerate(self.text):
            for w in {stem(x) for x in _TOK.findall(t)}: self.STEM[w].add(i)
            for c in _caps(t): self.CAPS[c].add(i)
        self.a2f, self.f2a = load_abbr()
        self.fulls = sorted(self.f2a, key=lambda f: -len(f.split()))

    def _phrase(self, phrase):
        """passages holding a multi-word phrase (all its stems in the passage, then the phrase itself)."""
        ws = [stem(x) for x in _TOK.findall(phrase)]
        s = set.intersection(*(self.STEM.get(w, set()) for w in ws)) if ws else set()
        rx = re.compile(r"\b" + r"\W+".join(re.escape(x) for x in _TOK.findall(phrase)) + r"\b", re.I)
        return {i for i in s if rx.search(self.text[i])}

    def forms(self, w, grow=True, plural=False):
        """2026-11-20 (switch STORY_WORD_FORMS, default off): the other forms of one plain query word that the corpus
        has -- base + er / ed / ing (e-final: + r / + d / - e + ing), and a query word ending in -ing / -ed / -er also
        means its base (when the base is in the corpus). Words under 4 letters, and the bases, never grow (no "ban" ->
        "banner"); no consonant doubling. General English morphology, no word lists: vote -> voter(s) / voted / voting,
        farmers -> farm / farming, arrested -> arrest."""
        V = self.STEM
        bases = {w}
        if plural:                                            # 2026-11-23 word fix (plural=1): the stemmer keeps
            if w.endswith(("u", "i")) and w + "s" in V: bases.add(w + "s")          # -us / -is words (bus, status), so
            if len(w) >= 5 and w.endswith(("us", "is")) and w[:-1] in V: bases.add(w[:-1])   # hindu <-> hindus only when
        if not grow: return bases                             # BOTH forms are in the corpus
        for suf in ("ing", "ed", "er"):
            if w.endswith(suf):
                b = w[:-len(suf)]
                if len(b) >= 4 and b in V: bases.add(b)
                if len(b) >= 3 and b + "e" in V: bases.add(b + "e")
        out = set(bases)
        for b in bases:
            if len(b) < 4 or not b.isalpha(): continue
            for f in (b + "er", b + "ed", b + "ing") + ((b + "r", b + "d", b[:-1] + "ing") if b.endswith("e") else ()):
                if f in V: out.add(f)
        return out

    def groups(self, q, forms=False, keys=False, plural=False):
        """-> [(label, set of passages)] one per content word / phrase of the question (all must hold).
        keys=True: (label, set, key) where key says how a token of a passage matches the group (for near=)."""
        out, rest = [], " " + q + " "
        low = rest.lower()
        for f in self.fulls:                                  # full forms typed out: Uttar Pradesh -> also UP
            k = low.find(" " + f + " ")
            if k < 0: continue
            s = self._phrase(f)
            for ab in self.f2a[f]: s |= self.CAPS.get(ab, set())
            out.append((f, s, ("phrase", [f], set(self.f2a[f])))); rest = rest[:k] + " " * (len(f) + 1) + rest[k + len(f) + 1:]; low = rest.lower()
        toks = _TOK.findall(rest); short = len(_TOK.findall(q)) <= 4
        for k, t in enumerate(toks):
            if (short and t.islower() and t in STOP and t.upper() in self.a2f and k in (0, len(toks) - 1)
                    and t not in ("who", "what", "when", "where", "why", "how", "which")):
                t = t.upper()                                 # "up elections": a short query's edge word read as UP
            if t.isupper() and 2 <= len(t) <= 6 and any(c.isalpha() for c in t):     # abbreviation: case-sensitive + full forms
                s = set(self.CAPS.get(t, set()))
                for f in self.a2f.get(t, ()): s |= self._phrase(f)
                out.append((t, s, ("phrase", sorted(self.a2f.get(t, ())), {t}))); continue
            w = t.lower()
            if w in STOP or (len(w) < 2 and not w.isdigit()): continue
            st = self.forms(stem(w), grow=forms, plural=plural) if (forms or plural) and t.isalpha() and len(w) >= 4 else {stem(w)}
            s = set()
            for x in st: s |= self.STEM.get(x, set())
            lab = w if len(st) == 1 else w + " (" + "/".join(sorted(st - {stem(w)})) + ")"
            out.append((lab, s, ("stems", st)))
        return out if keys else [(a, b) for a, b, _ in out]

    def _near(self, i, keys, near):
        """2026-11-20 (switch STORY_WORD_NEAR, default off): True when passage i holds one match of EVERY group inside
        a span of `near` tokens (the words said together, not scattered over a long passage)."""
        t = _DOTS.sub(lambda m: m.group(0).replace(".", "").replace(" ", "") + " ", self.text[i])
        toks = [(m.start(), m.group(0)) for m in _TOK.finditer(t)]
        starts = [a for a, _ in toks]
        pos = []
        for key in keys:
            p = set()
            if key[0] == "stems":
                p = {k for k, (_, x) in enumerate(toks) if stem(x) in key[1]}
            else:
                _, fulls, abbrs = key
                p = {k for k, (_, x) in enumerate(toks) if x in abbrs}
                for f in fulls:
                    rx = re.compile(r"\b" + r"\W+".join(re.escape(x) for x in _TOK.findall(f)) + r"\b", re.I)
                    for m in rx.finditer(t):
                        p.add(bisect.bisect_left(starts, m.start()))
            if not p: return False
            pos.append(sorted(p))
        ev = sorted((k, g) for g, ps in enumerate(pos) for k in ps)       # smallest window holding every group
        cnt, have, lo = collections.Counter(), 0, 0
        for hi in range(len(ev)):
            cnt[ev[hi][1]] += 1
            if cnt[ev[hi][1]] == 1: have += 1
            while have == len(pos):
                if ev[hi][0] - ev[lo][0] + 1 <= near: return True
                cnt[ev[lo][1]] -= 1
                if cnt[ev[lo][1]] == 0: have -= 1
                lo += 1
        return False

    def passages(self, q, forms=False, near=0, plural=False, scope="passage", rare=0.0, rare_mode="all", info=None):
        g = self.groups(q, forms=forms, keys=True, plural=plural)
        if not g: return [], []
        if scope == "story":                                  # 2026-11-23 word fix: every word anywhere in the story
            ss = set.intersection(*({self.story[i] for i in x} for _, x, _ in g))
            hit = {i for _, x, _ in g for i in x if self.story[i] in ss}
            return sorted(hit), [(lab, len(x)) for lab, x, _ in g]
        g.sort(key=lambda x: len(x[1]))
        s = set(g[0][1])
        for _, x, _ in g[1:]: s &= x
        if near and len(g) >= 2:
            s = {i for i in s if self._near(i, [k for _, _, k in g], near)}
        if rare and len(g) >= 2:                              # 2026-11-23 PLAN4 rare words (default off): a group held by
            lim = max(1, round(rare * self.n))                # <= rare x passages is RARE; with rare AND common groups a
            req = [x for x in g if len(x[1]) <= lim]          # passage needs only the rare ones (fallback: only when the
            if req and len(req) < len(g) and (rare_mode != "fallback" or not s):     # all-words net found nothing)
                s2 = set(req[0][1])
                for _, x, _ in req[1:]: s2 &= x
                if near and len(req) >= 2: s2 = {i for i in s2 if self._near(i, [k for _, _, k in req], near)}
                if info is not None:
                    info.update(rare_limit=lim, required=[lab for lab, _, _ in req], dropped=[lab for lab, x, _ in g if len(x) > lim],
                                added_passages=len(s2 - s))
                s = s | s2
        return sorted(s), [(lab, len(x)) for lab, x, _ in g]
