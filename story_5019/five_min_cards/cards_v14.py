"""Cards v14 = v13 with the ad rule rewritten (user 2026-11-03 06:00: "yes i want nov 1 cards as well ... if ads are
label properly then in my search i dont want ads transcribed data, i only want news data"):
  - 31 Oct v13: after a run of ads E4B kept writing "ad": true on the news that followed, with a news "about" of its own
    (PM Modi at Ekta Nagar, Kanimozhi's protest, Telugu crop rain): 9 of the 20 "ads only" windows end in real news and
    ~188 ad-flagged items read as news; the indexer drops every ad item, so that news was not findable. v14 says to
    decide each item from its own words and that a bulletin resumes after the break.
  - v13 also wrote about/names/keywords for ads (~45 tokens a card, 2,687 on one ads-only window) although its template
    shows {"ad":true,"starts"} only; v14 says so in words and lets one ad item cover a run of ads. "starts" stays: it
    marks where the ad break begins, so search can leave ad time out of the transcript net.
   python cards_v14.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]
Passes and retries as v6/v7/v9."""
import cards_v4 as v4
import cards_v6 as v6
import cards_v7 as v7  # noqa: F401  (wraps v4.ask: running text in, stamps out)
import cards_v13 as v13

AD_V13 = """Advertisements, promos, songs and music: {{"ad":true,"starts":"..."}}. News about prices, offers or markets is news, not an advertisement."""
AD_V14 = """Advertisements, promos, songs and music: write only {{"ad":true,"starts":"..."}} with nothing else (no names, about or keywords); one ad item may cover several advertisements in a row. Decide news or advertisement for each item from its own words, never from the item before it: a bulletin often comes back after an ad break, and everything reported after the break is news again. News about prices, offers or markets is news, not an advertisement."""
assert AD_V13 in v13.CARD_V13
CARD_V14 = v13.CARD_V13.replace(AD_V13, AD_V14)
v4.CARD_V4 = CARD_V14

if __name__ == "__main__":
    v6.main()
