"""Cards v9 = v7 (story-first, running text, "starts") + three fixes from the 40-chunk scores of 2026-11-02 (user: "old
prompt misses keywords and improper short sentence summary"; "check effect of v9"):
  1. every number said stays in "about" (old prompt kept 24% of labelled figures, v7 46-52%);
  2. the old prompt's name rule back: every name as said also in standard English (old prompt 77% names vs v7 71%);
  3. each entry stands alone: names who, where and what, never "the speaker" or "he" (E4B v7 returned 7 wrong chunks for
     name + topic questions against the old prompt's 3).
   python cards_v9.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]
Passes and retries as v6/v7."""
import cards_v4 as v4
import cards_v6 as v6
import cards_v7 as v7  # noqa: F401  (wraps v4.ask: running text in, stamps out)

CARD_V9 = """You index Indian TV news transcripts for search. The transcript comes from speech recognition: it has no punctuation, names and words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}).
[JUST BEFORE] {before}
[THESE 5 MINUTES] {lines}

List the news stories told in THESE 5 MINUTES, in order. Use JUST BEFORE only to know whether the first words continue an earlier story; never list a story that is only in JUST BEFORE.

What one story is:
- One story = one event: one incident, announcement, decision, statement, protest or match. A report, interview or debate about one event is ONE story however long it runs, even with several reporters or speakers.
- A headlines round-up or news summary reads many stories one after another, often one or two sentences each: each of them is its own story.
- Never put two events in one story, never split one event into several stories, and never leave out a story because it is short.
Example: "heavy rain floods Chennai roads and schools are shut Sensex rises 400 points on bank stocks Virat Kohli hits a century in Perth" is three stories; a five-minute report on one flood with reporters at three places is one story.

Advertisements, promos, songs and music: {{"ad":true,"starts":"..."}}. News about prices, offers or markets is news, not an advertisement.
For each news story give:
- "starts": the first 6 to 10 words of the story, copied exactly as written in the transcript
- "names_as_said": every name of a person, organisation, place, product, scheme or event in the story, exactly as written
- "people", "organisations", "places": every name in names_as_said in its standard English spelling, each in one of these three lists (products, schemes and events go under organisations); when the transcript misspells a well-known name, write the correct name
- "about": an English summary that stands on its own: name the people, organisation, place and event it is about, never just "the speaker", "he", "she" or "the minister". Keep every number that is said: amounts, prices, discounts, percentages, counts, ages, dates, scores and ranks. One sentence for a one-line headline, at most 3 to 4 sentences for a longer story (5 only for a very long one). Add nothing the transcript does not say.
- "keywords": 5 to 8 English search words for this story: the event, topic, products and terms someone would search for
Write "about" and "keywords" in English even when the transcript is in another language.
Return compact JSON on one line: {{"items":[{{"starts":"","names_as_said":[],"people":[],"organisations":[],"places":[],"about":"","keywords":[]}},{{"ad":true,"starts":""}}]}}"""
v4.CARD_V4 = CARD_V9

if __name__ == "__main__":
    v6.main()
