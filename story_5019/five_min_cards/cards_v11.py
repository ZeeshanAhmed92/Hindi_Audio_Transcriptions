"""Cards v11 = v10 + two changes after the 40-chunk scores of v10 (user 2026-11-02 23:00 "go ahead"):
  - "starts" back, but only the first 3-4 words: copying a story's opening words seems to make E4B mark where each story
    begins (v7 with starts: 99% of round-up topics; v10 without: 92%), at under half v7's cost;
  - keywords "at least 5, more when the story has them": uncapped v10 gave a median of 4 per entry (v7 5).
Below: the v10 notes it builds on.
Cards v10 (user 2026-11-02 23:00: "keeping 5 to 8 keywords can still miss keywords users search ... if keywords miss
then embedding matching will also fail ... keep output precise, no missing, no extra token, same like 12B did in v4 but
bcz of one short summary restriction I missed some"):
  - v7 input and story rule (running text, every round-up headline its own entry) and its worked example;
  - no "starts": it was only for the time inside the chunk and cost ~19% of output tokens; the time is found afterwards
    from names_as_said in the transcript lines (locate_names);
  - "about": every fact, compact, no filler, no length cap (the old one-short-sentence rule kept 24% of figures);
  - "keywords": no fixed count, every searchable term that is not already a name (names are indexed from their own
    fields), with synonyms and the Indian-language term in Latin letters;
  - one English "names" list mirroring names_as_said (the old prompt's "every name also in English" rule; 77% names).
   python cards_v11.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]
Passes and retries as v6/v7/v9."""
import difflib, re
import cards_v4 as v4
import cards_v6 as v6
import cards_v7 as v7  # noqa: F401  (wraps v4.ask: running text in, stamps out)

CARD_V11 = """You index Indian TV news transcripts for search. The transcript comes from speech recognition: it has no punctuation, names and words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}).
[JUST BEFORE] {before}
[THESE 5 MINUTES] {lines}

List every news story told in THESE 5 MINUTES, in order. Use JUST BEFORE only to know whether the first words continue an earlier story; never list a story that is only in JUST BEFORE.
- One story = one event. A report, interview or debate about one event is one story however long it runs. In a headlines round-up or news summary every headline is its own story, even a one-line mention. Never merge two events, never drop a short one.
Example: "heavy rain floods Chennai roads and schools are shut Sensex rises 400 points on bank stocks Virat Kohli hits a century in Perth" is three stories.
Advertisements, promos, songs and music: {{"ad":true,"starts":"..."}}. News about prices, offers or markets is news, not an advertisement.
For each story give:
- "starts": the first 3 to 4 words of the story, copied exactly as written in the transcript
- "names_as_said": every name of a person, organisation, place, product, scheme or event in the story, exactly as written
- "names": the same names in standard English spelling, one for each; when the transcript misspells a well-known name, write the correct name
- "about": every fact the story reports, written compactly in English without filler words: who did what, where and when, and every number, amount, price, discount, percentage, count and date. Use as many short sentences as the facts need; never drop a fact to keep it short and never add anything that is not said.
- "keywords": every other word someone might search for to find this story that is not already in names: the topic, the kind of event, objects, products, terms, their common synonyms, and the Indian-language word in Latin letters when people use it (for example Dhanteras, vote chori). At least 5, and more whenever the story has more, no repeats.
Write "about" and "keywords" in English even when the transcript is in another language.
Return compact JSON on one line: {{"items":[{{"starts":"","names_as_said":[],"names":[],"about":"","keywords":[]}},{{"ad":true,"starts":""}}]}}"""
v4.CARD_V4 = CARD_V11


def locate_names(lines, names_as_said):
    """mm:ss of the first transcript line that holds one of the entry's names as said (fuzzy, word level), else None."""
    for l in lines.split("\n"):
        m = re.match(r"\[(\d+):(\d\d)\] ?(.*)", l)
        if not m:
            continue
        words = m.group(3).split()
        for n in names_as_said or []:
            q = str(n).split()
            if q and any(difflib.SequenceMatcher(None, q, words[i:i + len(q)]).ratio() >= 0.8 for i in range(len(words))):
                return f"{m.group(1)}:{m.group(2)}"
    return None


# A summary this long has swallowed several stories (v11 put a 12-headline Thanthi TV round-up into one 377-word entry):
# such a card goes to the retry passes like a failed one (user 2026-11-02 23:15 "go ahead").
MERGED_WORDS = 150
_bad = v4.bad


def bad(r, w):
    why = _bad(r, w)
    if why:
        return why
    its = [x for x in r["card"].get("items", []) if isinstance(x, dict) and not x.get("ad")]
    return "merged" if any(len(str(x.get("about") or "").split()) > MERGED_WORDS for x in its) else None


v4.bad = bad
v6.RETRY_HINT = ("\nYour previous answer was invalid, cut off, listed no news, or put several different stories into one item. "
                 "Answer again with every news story of THESE lines as its own item.")

if __name__ == "__main__":
    v6.main()
