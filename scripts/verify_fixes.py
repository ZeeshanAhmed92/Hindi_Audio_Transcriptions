#!/usr/bin/env python3
"""Asserts for the recall fixes, none of which a running service can show.

Each block reproduces the failure it fixes, from the same functions the app
calls, and writes nothing anywhere:

  word bank      a marker written under an older correct_word must not be
                 wrapped a second time
  letter names   every letter's every alternate spelling must appear in some
                 generated combination
  search         a multi-word roman term must produce its joined re-spacings,
                 and a multi-word spelling must loosen to a NEAR query
  LLM review     a split or merged name must survive the guardrails, and an
                 insertion must still be rejected

    python scripts/verify_fixes.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm_correct
import translit_letters
import wordbank

FAILED = []


def check(name, got, want):
    ok = got == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        print(f"       got  {got!r}\n       want {want!r}")
        FAILED.append(name)


def check_that(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")
    if not cond:
        if detail:
            print(f"       {detail}")
        FAILED.append(name)


def word_bank():
    print("word bank — marker nesting")
    text = "कल महिंद्रा (महेंद्र) सिंह ने कहा"
    # The pair's correct_word was edited after the marker was written.
    out, n = wordbank.replace_word_keeping(text, "महेंद्र", "महिन्द्रा")
    check("an existing marker is not re-wrapped", (out, n), (text, 0))

    plain = "कल महेंद्र सिंह ने कहा"
    once, n1 = wordbank.replace_word_keeping(plain, "महेंद्र", "महिंद्रा")
    check("first sweep brackets the replaced spelling",
          (once, n1), ("कल महिंद्रा (महेंद्र) सिंह ने कहा", 1))
    twice, n2 = wordbank.replace_word_keeping(once, "महेंद्र", "महिंद्रा")
    check("re-running the same pair changes nothing", (twice, n2), (once, 0))

    # A word that is genuinely outside a marker is still corrected, even when
    # the same segment already carries one.
    mixed = "महिंद्रा (महेंद्र) और महेंद्र दोनों"
    out3, n3 = wordbank.replace_word_keeping(mixed, "महेंद्र", "महिन्द्रा")
    check("a loose occurrence beside a marker is still fixed",
          (out3, n3), ("महिंद्रा (महेंद्र) और महिन्द्रा (महेंद्र) दोनों", 1))


def letters():
    print("letter names — alternate coverage")
    table = {"n": ["IN", "N"], "h": ["ICH", "H"], "a": ["IA", "A"],
             "i": ["II", "I"]}
    forms = translit_letters.acronym_forms("NHAI", "odia", names=table)
    joined = [f for f in forms if " " not in f]
    for i, letter in enumerate("nhai"):
        alt = table[letter][1]
        want = "".join(table[c][0] for c in "nhai"[:i]) + alt + \
               "".join(table[c][0] for c in "nhai"[i + 1:])
        check_that(f"the alternate spelling of {letter.upper()} is reachable",
                   want in joined, f"{want} missing from {joined}")
    check_that("the all-alternate combination is generated",
               "NHAI" in joined, str(joined))

    # The three-letter case used to be the only one that worked, by fitting
    # the old cap exactly. It must not have lost anything.
    t3 = {"n": ["IN", "N"], "h": ["ICH", "H"], "i": ["II", "I"]}
    got = set(translit_letters.acronym_forms("NHI", "odia", names=t3))
    old = {"INICHII", "INICHI", "INHII", "INHI", "NICHII", "NICHI", "NHII", "NHI"}
    check_that("nothing the old generator produced was lost",
               old <= got, f"missing {old - got}")

    print("letter names — the alternates the archive writes")
    hi = translit_letters.acronym_forms
    check_that("BJP reaches the spaced spelling on air (बी ज पी)",
               "बी ज पी" in hi("BJP", "hindi"), str(hi("BJP", "hindi")))
    check_that("TV reaches टी व", "टी व" in hi("TV", "hindi"),
               str(hi("TV", "hindi")))
    check_that("NDTV reaches एन डी टी व",
               "एन डी टी व" in hi("NDTV", "hindi"), str(hi("NDTV", "hindi")))
    # A one-character alternate closed up against another name is an ordinary
    # word, not an initialism: इसी is "isi", यूज is "use", एव is a fragment.
    for acro, word in (("EC", "इसी"), ("UJ", "यूज"), ("AV", "एव")):
        check_that(f"{acro} does not generate the ordinary word {word}",
                   word not in hi(acro, "hindi"), str(hi(acro, "hindi")))
    # A derived table's alternates are whole letter names, so closing them up
    # stays an initialism and must not be caught by the same rule.
    gu = {"u": ["ઉ", "યુ"], "p": ["પી", "પિ"]}
    check_that("a multi-character alternate still joins (યુપી)",
               "યુપી" in translit_letters.acronym_forms("UP", "gujarati",
                                                       names=gu),
               str(translit_letters.acronym_forms("UP", "gujarati", names=gu)))


def acronym_reading():
    print("acronym index — what the reverse walk admits")
    import acronym_index
    idx = acronym_index.readings("hindi")
    for word, read in (("बीजेपी", "BJP"), ("टीवी", "TV"), ("जेपी", "JP"),
                       ("सीसीटीवी", "CCTV")):
        check_that(f"{word} still reads as {read}",
                   word in idx.get(read, ()), str(idx.get(read)))
    # Two letters spelled with a one-character alternate is an ordinary word,
    # and indexing it would answer a search for that acronym with the word.
    for word in ("इसी", "इज", "जज", "यूज", "एव"):
        where = [r for r, ws in idx.items() if word in ws]
        check_that(f"the ordinary word {word} is not read as an acronym",
                   not where, f"indexed as {where}")


def search():
    print("search — joined spellings and NEAR")
    import dashboard
    check("a three-word name produces its joins",
          dashboard._join_forms("jyotir aditya scindia"),
          ["jyotiraditya scindia", "jyotir adityascindia",
           "jyotiradityascindia"])
    check("an initialism is not glued to the next word",
          dashboard._join_forms("PM modi"), [])
    check("a single word has nothing to join",
          dashboard._join_forms("scindia"), [])
    check("a multi-word spelling loosens to NEAR",
          dashboard._near_query("ज्योतिरादित्य सिंधिया"),
          'NEAR("ज्योतिरादित्य" "सिंधिया", %d)' % dashboard.NEAR_GAP)
    check("a single-word spelling does not",
          dashboard._near_query("सिंधिया"), "")


def boolean():
    print("boolean queries — negated groups")
    import query_parse

    def expr(q):
        # Each leaf becomes its own name, so the shape is readable and the
        # test says nothing about how a term happens to transliterate today.
        return query_parse.to_fts(query_parse.parse(q), lambda t: t)

    check("a negated group goes whole to the NOT right-hand side",
          expr("modi NOT (sarkar OR bjp)"), "((modi) NOT ((sarkar) OR (bjp)))")
    check("a negated AND group is kept as one too",
          expr("modi NOT (sarkar AND bjp)"), "((modi) NOT ((sarkar) AND (bjp)))")
    check("repeated NOT still works",
          expr("modi NOT sarkar NOT bjp"), "((modi) NOT ((sarkar) OR (bjp)))")
    check("double negation collapses",
          expr("modi NOT NOT sarkar"), "((modi) AND (sarkar))")
    check("plain AND is unchanged", expr("modi AND sarkar"),
          "((modi) AND (sarkar))")
    check("plain OR is unchanged", expr("modi OR sarkar"),
          "((modi) OR (sarkar))")
    check("two bare words stay one phrase", expr("modi sarkar"), "(modi sarkar)")

    for q in ("NOT sarkar", "modi OR NOT sarkar"):
        try:
            expr(q)
            check_that(f"{q!r} is refused", False, "no error raised")
        except query_parse.QueryError:
            check_that(f"{q!r} is refused", True)


def llm_review():
    print("LLM review — split and merged names")
    orig = "मंत्री ज्योतिर आदित्य सिंधिया ने कहा"
    fixed = "मंत्री ज्योतिरादित्य सिंधिया ने कहा"
    declared = [{"wrong_word": "ज्योतिर आदित्य",
                 "right_word": "ज्योतिरादित्य", "type": "proper_noun"}]
    pairs = llm_correct._pairs_for(orig, fixed, declared, language="hindi")
    check("a split name survives as one pair",
          [(p["wrong_word"], p["correct_word"], p["entity_type"]) for p in pairs],
          [("ज्योतिर आदित्य", "ज्योतिरादित्य", "proper_noun")])

    # The same edit reported the other way round: the model quotes only the
    # joined form, and the type must still be found.
    pairs = llm_correct._pairs_for(
        orig, fixed, [{"wrong_word": "ज्योतिरआदित्य",
                       "right_word": "ज्योतिरादित्य", "type": "proper_noun"}],
        language="hindi")
    check_that("a loosely quoted name still carries its type",
               len(pairs) == 1, str(pairs))

    merged = llm_correct._pairs_for(
        "मंत्री ज्योतिरादित्य सिंधिया", "मंत्री ज्योतिर आदित्य सिंधिया",
        [{"wrong_word": "ज्योतिरादित्य", "right_word": "ज्योतिर आदित्य",
          "type": "proper_noun"}], language="hindi")
    check_that("a merged name survives too", len(merged) == 1, str(merged))

    check("an added word is still rejected",
          llm_correct._pairs_for("मंत्री सिंधिया ने कहा",
                                 "मंत्री ज्योतिरादित्य सिंधिया ने कहा",
                                 [{"wrong_word": "सिंधिया",
                                   "right_word": "ज्योतिरादित्य सिंधिया",
                                   "type": "proper_noun"}],
                                 language="hindi"), [])
    check("a dropped word is still rejected",
          llm_correct._pairs_for("मंत्री ज्योतिरादित्य सिंधिया ने कहा",
                                 "मंत्री सिंधिया ने कहा",
                                 [{"wrong_word": "ज्योतिरादित्य सिंधिया",
                                   "right_word": "सिंधिया",
                                   "type": "proper_noun"}],
                                 language="hindi"), [])
    check("an unchanged sentence yields nothing",
          llm_correct._pairs_for("मंत्री सिंधिया ने कहा",
                                 "मंत्री सिंधिया ने कहा", [],
                                 language="hindi"), [])
    check("a rewritten sentence is still rejected",
          llm_correct._pairs_for(
              "मंत्री सिंधिया ने कहा कि सड़क बनेगी",
              "आज दिल्ली में बारिश हुई और लोग परेशान",
              [{"wrong_word": "मंत्री", "right_word": "आज",
                "type": "proper_noun"}], language="hindi"), [])


def main():
    import db
    db.init_dashboard_db()
    for block in (word_bank, letters, acronym_reading, search, boolean,
                  llm_review):
        block()
        print()
    if FAILED:
        print(f"{len(FAILED)} check(s) failed: {', '.join(FAILED)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
