"""One planner + one judge request to the LLM server with the engine's OWN llm(), schemas and prompts (taken from
engine_v2.py without loading the index). Generic made-up input. Exit 0 only when both replies parse with the right keys.
   python smoke_llm.py [url]"""
import ast, json, re, sys, time
import requests
src = open("/home/mediaplanet/.cache/v2_test/engine_v2.py").read(); env = {"json": json, "re": re, "requests": requests}
want = {"llm", "PLAN_SCHEMA", "PLAN_PROMPT", "JUDGE_SCHEMA", "JUDGE_PROMPT"}
for n in ast.parse(src).body:
    if (isinstance(n, ast.FunctionDef) and n.name in want) or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in want for t in n.targets)):
        exec(compile(ast.Module([n], []), "engine_v2", "exec"), env)
env.update(LLM_URL=sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1", LLM_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ", LLM_TIMEOUT=120)
t = time.time(); p, pt, ct = env["llm"]([{"role": "user", "content": env["PLAN_PROMPT"].format(q="new airport opening date")}], env["PLAN_SCHEMA"], 400)
assert isinstance(p, dict) and p.get("core_subject") and isinstance(p.get("fts_queries"), list), p
print(f"planner OK {time.time() - t:.1f}s {pt}+{ct} tok:", json.dumps(p)[:300], flush=True)
stories = "\n".join([
    '[1] (News One, 14 Nov 08:10) Summary: The state government announced that the new airport will open to passengers in March. | Context: - | Snippet: "The new airport will open in March, the minister said."',
    '[2] (News Two, 14 Nov 08:20) Summary: A cricket team won its league match by six wickets. | Context: - | Snippet: "They won by six wickets."'])
t = time.time(); j, pt, ct = env["llm"]([{"role": "user", "content": env["JUDGE_PROMPT"].format(raw="new airport opening date", core=p["core_subject"], stories=stories)}],
                                        env["JUDGE_SCHEMA"], 340)
res = j.get("results") if isinstance(j, dict) else j
assert isinstance(res, list) and {int(o["id"]) for o in res} <= {1, 2} and all(o["match"] in ("high", "medium", "no") for o in res), j
print(f"judge OK {time.time() - t:.1f}s {pt}+{ct} tok:", json.dumps(res)[:400], flush=True)
