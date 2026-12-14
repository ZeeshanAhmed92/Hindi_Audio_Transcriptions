"""Cards with Telugu-LLM-Labs/Indic-gemma-7b-finetuned-sft-Navarasa-2.0 (user 2026-11-02: "i wanna test Navarasa-2.0 on
both gpus, see its performance"), v9 prompt, same retries as cards_v6/v7/v9.
Navarasa is Gemma 7B LoRA-tuned on Alpaca data and expects "### Instruction: / ### Input: / ## Response:" (model card),
not a chat template, so the v9 prompt is sent through llama-server's raw /completion endpoint: the rules as the
instruction, the broadcast (channel, JUST BEFORE, THESE 5 MINUTES as running text) as the input, JSON enforced by schema.
   python cards_navarasa.py <windows json> <tag> <ports> <workers> [--ids ids.txt] [--limit N]"""
import json, time, urllib.error, urllib.request
import cards_v4 as v4
import cards_v6 as v6
import cards_v7 as v7
import cards_v9 as v9

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object"}}}, "required": ["items"]}


def alpaca(w, hint=""):
    full = v9.CARD_V9.format(lang=w["lang"].title(), channel=w["channel"], before=v7.plain(w["before"]), lines=v7.plain(w["lines"]))
    i = full.index("Five minutes of a broadcast"); j = full.index("\n\nList the news stories")
    instruction = full[:i].strip() + "\nThe transcript is given in Input.\n\n" + full[j:].strip() + hint
    return f"### Instruction: {instruction}\n### Input: {full[i:j].strip()}\n## Response: "


def ask(w, port, max_tokens, hint=""):
    body = {"prompt": alpaca(w, hint), "n_predict": max_tokens, "temperature": 0, "json_schema": SCHEMA, "cache_prompt": False}
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), ConnectionRefusedError) or "refused" in str(e).lower():
            return None
        return {"card": {"error": str(e)[:300]}, "secs": round(time.time() - t, 2)}
    except Exception as e:
        return {"card": {"error": str(e)[:300]}, "secs": round(time.time() - t, 2)}
    raw = d.get("content") or ""
    try:
        card = json.loads(raw)
        if not isinstance(card, dict):
            card = {"error": "bad json", "raw": raw[:3000]}
    except Exception:
        card = {"error": "bad json", "raw": raw[:3000]}
    limit = d.get("stop_type") == "limit" or (d.get("tokens_predicted") or 0) >= max_tokens
    return {"card": card, "secs": round(time.time() - t, 2), "in_tokens": d.get("tokens_evaluated"),
            "out_tokens": d.get("tokens_predicted"), "finish": "length" if limit else "stop"}


v4.ask = ask                               # cards_v6.main and cards_v4.halves call v4.ask

if __name__ == "__main__":
    v6.main()
