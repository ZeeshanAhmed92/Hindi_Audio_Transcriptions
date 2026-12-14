"""Cards v8, a search index rather than stories (user 2026-11-02: "my end goal is to retrieve all related chunks against my
query; i dont mind over splitting; instead of going on story basis we can look another way; if i write right word and
have misspel in card summary or transcript and vice versa i should retrieve that results").
   python cards_v8.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]
Same input as v7 (running text, no [mm:ss] stamps; time found afterwards from "starts" with cards_v7.locate). Asks for one
entry per headline / event / claim / announcement / statement, splitting when unsure (more entries beat a missed one);
every name in standard English spelling with obvious speech-recognition misspellings corrected, plus the spelling as
said; 1-2 sentence "about" keeping every name and number; keywords include common alternative spellings and the
Indian-language term in Latin letters. Passes and retries as v6/v7."""
import cards_v4 as v4
import cards_v6 as v6
import cards_v7 as v7  # noqa: F401  (wraps v4.ask: running text in, stamps out)

CARD_V8 = """You build a search index of Indian TV news. The transcript comes from speech recognition: it has no punctuation, names and words may be misspelled or garbled, and it may be in any Indian language or English.

Five minutes of a broadcast ({lang}, {channel}).
[JUST BEFORE] {before}
[THESE 5 MINUTES] {lines}

List everything reported in THESE 5 MINUTES as search entries, in order. Make one entry for every headline, event, incident, announcement, claim, figure or statement. When unsure whether two things are one entry or two, make two: an extra entry costs nothing, a missed one can never be found. Skip nothing, however short. Use JUST BEFORE only for context; never make an entry for something that is only in JUST BEFORE.

Advertisements, promos, songs and music: {{"ad":true,"starts":"..."}}. News about prices, offers or markets is news, not an advertisement.
For each entry give:
- "starts": the first 6 to 10 words of the entry, copied exactly as written in the transcript
- "names": every person, organisation, place, product, scheme or event named, in standard English spelling; when the transcript misspells a well-known name, write the correct name
- "names_as_said": the same names exactly as written in the transcript
- "about": one or two English sentences saying what is reported, keeping every name, place, number, amount, price, discount, percentage and date
- "keywords": 5 to 8 search words someone might type for this entry: the event, topic and terms in English, common alternative spellings, and the Indian-language term in Latin letters when people use it (for example Dhanteras, vote chori)
Write "about" and "keywords" in English even when the transcript is in another language.
Return compact JSON on one line: {{"items":[{{"starts":"","names":[],"names_as_said":[],"about":"","keywords":[]}},{{"ad":true,"starts":""}}]}}"""
v4.CARD_V4 = CARD_V8

if __name__ == "__main__":
    v6.main()
