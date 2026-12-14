"""Answer keys of 20-21 Nov (my reading) for the IN questions, as label letters g / b / j."""
import json, re
R = "/home/mediaplanet/.cache/translate_bakeoff/up_check/recall_check_nov20"
def keys():
    K = {}
    lines = [l for l in open(f"{R}/hv_returned.txt") if l.strip()]
    BORDER = {100, 102, 113, 119, 126, 130, 150, 152, 160, 164, 165}
    JUNK = {93, 99, 101, 109, 111, 115, 120, 132, 133, 136, 137, 138, 140, 143, 157, 158, 161, 162, 166, 167, 168, 169, 173}
    hv = "Stories on hindu vote"
    for n, l in enumerate(lines, 1): K[(hv, l.split()[0])] = "j" if n in JUNK else "b" if n in BORDER else "g"
    ON = {1, 2, 5, 6, 9, 15, 16, 17, 18, 19, 22, 23, 24, 27, 28, 29, 31, 33, 34, 36, 37, 39, 40, 42, 43, 44, 48}; OFF = {8, 32}
    miss = re.findall(r"^## (\S+)", open(f"{R}/hv_missed.txt").read(), re.M)
    for n, sid in enumerate(miss, 1): K[(hv, sid)] = "g" if n in ON else "j" if n in OFF else "b"
    on27 = [miss[n - 1] for n in sorted(ON)]
    u = "Stories on under 19 Asia cup"
    for b in ("b6", "b7"):
        for r in json.load(open(f"{R}/s5019_Stories_on_under_19_Asia_cup_{b}.json"))["rows"]:
            K[(u, r["story_id"])] = "j" if r["story_id"] == "357202915_045" else "g"
    for sid in "357203336_033 357203336_034 357203336_035 357824021_049 357966065_002 357965794_002 357966065_003 357966031_003 357824354_035 357966133_053".split():
        K[(u, sid)] = "g"
    for sid in "356656645_019 356656692_081 356759768_024 356759917_062 356759719_082 357203812_003 357203700_018 357966606_082".split():
        K[(u, sid)] = "j"
    return K, on27
