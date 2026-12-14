"""Copy of split.sentences() from ~/.cache/translate_bakeoff/split.py (that file runs on import)."""
import re
def sentences(text):
    t = " ".join((text or "").replace("**", "").split())
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])[\"”’']?\s+(?=[\"“‘'A-Z0-9(])", t) if p.strip()]
    return parts or ([t] if t else [])
