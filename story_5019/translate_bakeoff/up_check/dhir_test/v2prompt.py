"""Prompts of the developer-plan test (frozen before the run; sha in frozen.json).
HEAD/TAIL/SCHEMA = context v2: the developer's fields (subject, main_event, topic, location, entities, related_event,
related_event_evidence, search_description) + location_evidence + the live tone/category, his rule sentence word for
word, schema-forced JSON. The fixed instructions come FIRST (identical for every story -> cached prefix).
VB = one NEW/SAME request per clip: every cut of the clip with its 3 sentences before / 4 after (as the live check),
answer forced to a JSON list of exactly one NEW|SAME per cut."""
CATS = ["politics", "government & policy", "crime & law", "business & economy", "international", "sports", "entertainment",
        "health", "science & technology", "weather & disaster", "religion & culture", "society", "education", "other"]
HEAD = ("You write search context for news stories from Indian TV news channels. The text is an English translation; the "
        "speech recognition and translation can have errors.\n\n"
        "You get one STORY, the end of the story just before it and the start of the story just after it on the same channel, "
        "and stories on other channels at about the same time that may or may not be the same news.\n\n"
        "Answer with one JSON object with these fields:\n"
        "- tone: positive (achievement, development, relief, success, celebration, help or good news for people), negative "
        "(crime, violence, accident, disaster, death, conflict, attack or allegation, scandal, loss, hardship) or neutral "
        "(factual or procedural update, announcement, schedule, statement without a clear good or bad turn, mixed)\n"
        "- category: one of " + ", ".join(CATS) + "\n"
        "- subject: what the STORY is about (at most 12 words)\n"
        "- main_event: what actually happened (at most 12 words)\n"
        "- topic: the general subject, such as political defections or cricket (at most 4 words)\n"
        "- location: the city or district, state or country the STORY is about; null unless supported by evidence\n"
        "- location_evidence: the exact words, copied from the text, that support the location; null if none\n"
        "- entities: the important people and organisations of the STORY (at most 6)\n"
        "- related_event: the wider event the STORY is part of, for example an election, a court case, a disaster, a festival, "
        "a war, a tournament; null unless it is established\n"
        "- related_event_evidence: the exact words, copied from the text, that establish the connection; null if none\n"
        "- search_description: a concise description combining the established information (at most 30 words)\n\n"
        "Rules: Use the STORY to establish the main subject and event. Use neighbouring stories only to establish additional "
        "relationships when explicit evidence supports them. Never transfer an event, location or entity from another story "
        "merely because it is temporally close or semantically similar. Use general knowledge only for plain facts such as the "
        "state a party, leader or city belongs to. Use null for anything you are not sure of; never guess. Evidence must be "
        "copied word for word from the text.\n\n")
TAIL = ("STORY ({channel}, {time}):\n{text}\n\nJUST BEFORE IT, SAME CHANNEL:\n{before}\n\nJUST AFTER IT, SAME CHANNEL:\n{after}\n\n"
        "OTHER CHANNELS, SAME TIME:\n{others}")
_s = lambda n: {"type": "string", "maxLength": n}
_ns = lambda n: {"type": ["string", "null"], "maxLength": n}
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"tone": {"enum": ["positive", "negative", "neutral"]}, "category": {"enum": CATS},
                         "subject": _s(120), "main_event": _s(120), "topic": _s(50), "location": _ns(80),
                         "location_evidence": _ns(160), "entities": {"type": "array", "items": _s(60), "maxItems": 6},
                         "related_event": _ns(100), "related_event_evidence": _ns(200), "search_description": _s(260)}}
SCHEMA["required"] = list(SCHEMA["properties"])
# fallback if this llama-server cannot read ["string","null"] types
_ns2 = lambda n: {"anyOf": [{"type": "string", "maxLength": n}, {"type": "null"}]}
SCHEMA_B = {**SCHEMA, "properties": {k: (_ns2(v["maxLength"]) if isinstance(v.get("type"), list) else v)
                                     for k, v in SCHEMA["properties"].items()}}

VB = ("These are places in the English translation of an Indian TV news channel (the speech recognition and translation can "
      "have errors) where a new item may start. Each PLACE shows the sentences just BEFORE it and just AFTER it.\n\n{places}\n\n"
      "For each PLACE: does the first AFTER sentence start a NEW item -- a different news story, a different headline, an "
      "advertisement or promotion, or a programme opening/closing -- or does it continue the SAME story as the BEFORE sentences "
      "(same event, same report, same discussion)? Answer with a JSON list of {n} words, one per PLACE in order, each NEW or SAME.")


def vb_prompt(places):
    """places: list of (before sentences, after sentences)"""
    body = "\n\n".join(f"PLACE {k + 1}\nBEFORE:\n" + "\n".join(b) + "\nAFTER:\n" + "\n".join(a) for k, (b, a) in enumerate(places))
    return VB.format(places=body, n=len(places))


def vb_schema(n):
    return {"type": "array", "items": {"enum": ["NEW", "SAME"]}, "minItems": n, "maxItems": n}
