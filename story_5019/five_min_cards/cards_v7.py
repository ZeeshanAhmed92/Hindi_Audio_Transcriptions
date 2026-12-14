"""Cards v7, story-first (user 2026-11-02 "switch", after v6 on Gemma 4 E4B still made one item per 30-second line:
13 items for one 5-minute report, round-up headlines sharing a line still merged, 1,761 output tokens per card).
   python cards_v7.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]
The model sees the transcript as running text without the [mm:ss] line stamps, so a line can no longer pass for a story;
each story comes back with "starts" (its first 6-10 words as written) and its time is found afterwards from where those
words stand in the transcript (locate()). One story = one event: a long report is one story, every round-up headline its
own. "about" 1 sentence for a headline, at most 3-4 (5) otherwise, every name / place / number / amount / discount /
date kept (user: "3 4 lines max or 5 but no keywords should be missed"); 5-8 keywords. Passes and retries as v6."""
import difflib, re, sys
import cards_v4 as v4
import cards_v6 as v6

CARD_V7 = """You index Indian TV news transcripts for search. The transcript comes from speech recognition: it has no punctuation, names and words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}).
[JUST BEFORE] {before}
[THESE 5 MINUTES] {lines}

List the news stories told in THESE 5 MINUTES, in order. Use JUST BEFORE only to know whether the first words continue an earlier story; never list a story that is only in JUST BEFORE.

What one story is:
- One story = one event: one incident, announcement, decision, statement, protest or match. A report, interview or debate about one event is ONE story however long it runs, even with several reporters or speakers.
- A headlines round-up or news summary reads many stories one after another, often one or two sentences each: each of them is its own story.
- Never put two events in one story, never split one event into several stories, and never leave out a story because it is short.
Example: "heavy rain floods Chennai roads and schools are shut Sensex rises 400 points on bank stocks Virat Kohli hits a century in Perth" is three stories; a five-minute report on one flood with reporters at three places is one story.

Advertisements, promos, songs and music: {{"ad":true,"starts":"..."}}.
For each news story give:
- "starts": the first 6 to 10 words of the story, copied exactly as written in the transcript
- "names_as_said": every name of a person, organisation, place, product or scheme in the story, exactly as written
- "people", "organisations", "places": the names of people, organisations and places in their standard English spelling
- "about": an English summary: one sentence for a one-line headline, at most 3 to 4 sentences for a longer story (5 only for a very long one). Keep every key detail: who, what, where, when, and every number, amount, price, discount, percentage and date. Add nothing the transcript does not say.
- "keywords": 5 to 8 English search words for this story
Write "about" and "keywords" in English even when the transcript is in another language.
Return compact JSON on one line: {{"items":[{{"starts":"","names_as_said":[],"people":[],"organisations":[],"places":[],"about":"","keywords":[]}},{{"ad":true,"starts":""}}]}}"""
STAMP = re.compile(r"\[\d+:\d\d\] ?")


def plain(text):
    """Transcript lines as running text: the [mm:ss] stamps and line breaks removed."""
    return " ".join(STAMP.sub("", l).strip() for l in (text or "").split("\n") if l.strip())


_ask = v4.ask


def ask(w, port, max_tokens, hint=""):
    return _ask(dict(w, lines=plain(w["lines"]), before=plain(w["before"])), port, max_tokens, hint)


def locate(lines, starts):
    """(mm:ss, score) where `starts` begins in the window: best fuzzy match of its words against every word position,
    the time interpolated inside the 30-second line (line start + share of its words before the match)."""
    words = []                               # (word, line start s, position share in line)
    for l in lines.split("\n"):
        m = re.match(r"\[(\d+):(\d\d)\] ?(.*)", l)
        if not m:
            continue
        t0, ws = int(m.group(1)) * 60 + int(m.group(2)), m.group(3).split()
        words += [(x, t0, k / max(1, len(ws))) for k, x in enumerate(ws)]
    q = (starts or "").split()
    if not q or not words:
        return None, 0.0
    best, bi = 0.0, 0
    for i in range(len(words)):
        r = difflib.SequenceMatcher(None, q, [x for x, _, _ in words[i:i + len(q)]]).ratio()
        if r > best:
            best, bi = r, i
    _, t0, share = words[bi]
    s = int(t0 + 30 * share)
    return f"{s // 60:02d}:{s % 60:02d}", round(best, 2)


v4.CARD_V4 = CARD_V7                       # v4.ask (wrapped below) formats this prompt
v4.ask = ask

if __name__ == "__main__":
    v6.main()
