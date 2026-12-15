"""Step 7: test the agent on 18 candidate profiles with the real model.
For each profile we check, automatically:
  - top job:  the expected job is recommended first (or nothing is recommended, if nothing fits)
  - question: the agent asks when the profile is vague, and does not ask when it is clear
  - gap:      a requirement the candidate never mentioned is marked as not shown
The first 12 profiles were used while improving the agent's instructions. The last 6 (FRESH) were added
afterwards, so their results are the fairer measure.
Every answer is saved to evaluation/agent_results.csv so it can be read and checked by hand."""
import csv
import time

from agent import AgentRun

# profile, reply if asked, expected first job (None = no job fits), should it ask (None = either is fine), known gap
TESTS = [
    ("ICU nurse with 3 years of ventilator experience", "", "job1", False, "German B2"),
    ("Emergency nurse, I triage walk-in patients every day", "", "job11", False, "ACLS certification required"),
    ("Nurse who visits patients at home to change wound dressings", "", "job16", False, "driving license required"),
    ("Physiotherapist for stroke patients, balance and gait training", "", "job20", False, "inpatient rehab center"),
    ("Pharmacist who checks drug interactions on hospital wards and advises doctors", "", "job33", False, None),
    ("Doctor who does skin cancer screening", "", "job28", False, None),
    ("Therapist for swallowing and speech problems", "", "job21", False, None),
    ("Physiotherapist, only looking for work in Berlin", "", "job20", None, "Stroke and Parkinson's rehabilitation"),
    ("Entry-level hospital helper, no degree", "", "job40", None, None),
    ("I want a job in healthcare", "I am a dental hygienist, I clean teeth and teach oral health", "job39", True, "dental X-rays"),
    ("Need a job, please help", "I assign ICD-10 billing codes to diagnoses", "job36", True, "documentation review"),
    ("Software developer with 5 years of Java", "I only want to write software", None, None, None),
]
FRESH = [
    ("Surgeon with laparoscopy experience", "", "job27", False, "surgical board certification"),
    ("I perform ultrasound exams on pregnant women", "", "job30", False, "image documentation"),
    ("Nurse looking after premature babies in incubators", "", "job13", False, "parent guidance"),
    ("Lab scientist who cultures samples and tests antibiotic resistance", "", "job31", False, None),
    ("Nurse giving chemotherapy to cancer patients", "", "job15", False, None),
    ("Hello, what can you do for me?", "I am a paramedic working on an ambulance", "job38", True, "driving license"),
]

rows = []
passed = {group: {"top job": [], "question": [], "gap": []} for group in ("tuned", "fresh")}
steps = rejected = failed = 0
for number, (profile, reply, expected, should_ask, gap) in enumerate(TESTS + FRESH):
    group = "tuned" if number < len(TESTS) else "fresh"
    run = AgentRun(profile)
    start = time.time()
    try:
        run.advance()
        while run.question:
            run.reply(reply)
    except Exception as e:  # keep going, and count the run as failed
        failed += 1
        print(f"ERROR {type(e).__name__}: {str(e)[:120]} | {profile}")
    matches = run.result["matches"] if run.result else []
    first = matches[0] if matches else None

    top_ok = run.result is not None and (first["job_id"] if first else None) == expected
    ask_ok = None if should_ask is None else (run.questions_asked > 0) == should_ask
    gap_ok = None if gap is None else bool(first and first["job_id"] == expected and gap in first["not_shown"])
    for name, ok in (("top job", top_ok), ("question", ask_ok), ("gap", gap_ok)):
        if ok is not None:
            passed[group][name].append(ok)
    steps += run.steps
    rejected += run.rejected
    answer = "\n".join(
        f"{m['title']} ({m['city']}) | shown: "
        + "; ".join(f"{c['requirement']} <- \"{c['evidence']}\"" for c in m["shown"])
        + " | not shown: " + "; ".join(m["not_shown"])
        for m in matches
    )
    rows.append([group, profile, expected or "none", first["job_id"] if first else "none", top_ok, ask_ok, gap_ok,
                 run.steps, run.searches, run.questions_asked, run.rejected, run.model, round(time.time() - start, 1),
                 answer, "\n".join(run.trace)])
    print(f"top={top_ok} question={ask_ok} gap={gap_ok} steps={run.steps} rejected={run.rejected} | {profile}")
    time.sleep(10)  # stay under the free-tier rate limit

print("\n=== Summary ===")
for group, checks in passed.items():
    print(f"{group}: " + ", ".join(f"{name} {sum(r)}/{len(r)}" for name, r in checks.items()))
print(f"average model calls per run: {steps / len(rows):.1f}, answers rejected by the checks: {rejected}, failed runs: {failed}")

with open("evaluation/agent_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "profile", "expected", "first_job", "top_ok", "question_ok", "gap_ok", "steps", "searches",
                "questions", "rejected", "model", "seconds", "answer", "trace"])
    w.writerows(rows)
print("Saved evaluation/agent_results.csv")
