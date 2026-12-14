"""PLAN6 shared: labels already read (keys2, labels5, labels6 whole-story blocks) and the LC / KW Direct sets."""
import json, re, sys
W = "/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test"; V = "/home/mediaplanet/.cache/v2_test"; sys.path.insert(0, W)
from keys2 import keys
K, ON27 = keys()
P5 = json.load(open(f"{W}/read5_pairs.json"))["pairs"]
L5 = {int(m.group(1)): m.group(2) for l in open(f"{W}/labels5.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
P6 = json.load(open(f"{V}/read6_pairs.json"))["pairs"]
L6 = {int(m.group(1)): m.group(2) for l in open(f"{V}/labels6.txt") for m in [re.match(r"^(\d+)\s+([gbj])\b", l)] if m}
SPLIT6 = {int(m.group(1)) for m in re.finditer(r"^## (\d+) .*\n\s+\S+ \(part of a split story\)", open(f"{V}/read6.txt").read(), re.M)}
def known(q, i):
    if (q, i) in K: return K[(q, i)]
    p = P5.get(f"{q}|{i}")
    if p and L5.get(p["n"]): return L5[p["n"]]
    p = P6.get(f"{q}|{i}")
    if p and p["n"] not in SPLIT6 and L6.get(p["n"]): return L6[p["n"]]
    return None
LC = json.load(open(f"{W}/results4.json"))
direct = lambda rows: {r["id"] for r in rows if r["tab"] == "direct"}
