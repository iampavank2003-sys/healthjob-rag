"""Offline tests for the agent's control flow and checks. A scripted fake model is used, so no API calls are made.
Run: python -m unittest test_agent -v   (after python ingest.py)"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "not-used")
from google.genai import errors, types

import agent
from agent import AgentError, AgentRun, requirements_of

PROFILE = "ICU nurse, 3 years with ventilators"


def turn(*calls):
    """A fake model reply containing the given (tool name, arguments) calls."""
    parts = [types.Part(function_call=types.FunctionCall(id=str(i), name=n, args=a)) for i, (n, a) in enumerate(calls)]
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=parts))])


def submit(job_id="job1", evidence="ICU nurse", drop=0):
    checks = [{"requirement": r, "shown": i == 0, "evidence": evidence if i == 0 else ""}
              for i, r in enumerate(requirements_of(job_id))]
    match = {"job_id": job_id, "reason": "Fits.", "checks": checks[: len(checks) - drop]}
    return "submit_matches", {"summary": "Done.", "matches": [match]}


SEARCH = ("search_jobs", {"query": "ICU nurse ventilator"})
READ = ("get_requirements", {"job_id": "job1"})


class AgentTests(unittest.TestCase):
    def start(self, *turns, profile=PROFILE):
        self.sent = []
        replies = iter(turns)

        def fake(contents, config, preferred=None):
            self.sent.append((list(contents), config))
            return next(replies), "fake"

        patcher = patch.object(agent, "call_model", fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return AgentRun(profile).advance()

    def test_accepts_a_correct_answer(self):
        run = self.start(turn(SEARCH), turn(READ), turn(submit()))
        self.assertEqual(run.result["matches"][0]["title"], "Registered Nurse - ICU")
        self.assertEqual(len(run.result["matches"][0]["not_shown"]), 3)
        self.assertEqual(run.rejected, 0)

    def test_rejects_invented_evidence_then_accepts_the_fix(self):
        run = self.start(turn(SEARCH), turn(READ), turn(submit(evidence="speaks German B2")), turn(submit()))
        self.assertEqual(run.rejected, 1)
        self.assertIsNotNone(run.result)

    def test_rejects_a_skipped_requirement(self):
        run = self.start(turn(SEARCH), turn(READ), turn(submit(drop=1)), turn(submit()))
        self.assertEqual(run.rejected, 1)

    def test_rejects_unread_and_unknown_jobs(self):
        run = self.start(turn(SEARCH), turn(submit()), turn(("get_requirements", {"job_id": "job999"})), turn(READ), turn(submit()))
        self.assertEqual(run.rejected, 1)
        self.assertNotIn("job999", run.read)

    def test_empty_answer_needs_a_search_first(self):
        nothing = ("submit_matches", {"summary": "Nothing fits.", "matches": []})
        run = self.start(turn(nothing), turn(SEARCH), turn(nothing))
        self.assertEqual((run.rejected, run.result["matches"]), (1, []))

    def test_question_pauses_and_the_reply_counts_as_evidence(self):
        run = self.start(turn(SEARCH, ("ask_candidate", {"question": "Which field?"})),
                         turn(READ), turn(submit(evidence="intensive care")), profile="I want a job")
        self.assertEqual(run.question, "Which field?")
        self.assertIsNone(run.result)
        run.reply("Intensive care")
        self.assertIsNone(run.question)
        self.assertIsNotNone(run.result)
        # both tool calls of the paused turn must get a response
        names = [p.function_response.name for p in self.sent[1][0][-1].parts]
        self.assertEqual(names, ["search_jobs", "ask_candidate"])

    def test_bad_arguments_do_not_crash_the_run(self):
        run = self.start(turn(("search_jobs", {"wrong": 1})), turn(SEARCH), turn(READ), turn(submit()))
        self.assertIsNotNone(run.result)

    def test_stops_when_the_model_never_finishes(self):
        with self.assertRaises(AgentError):
            self.start(*[turn(SEARCH)] * 50)
        self.assertEqual(len(self.sent), agent.MAX_STEPS)
        allowed = self.sent[-1][1].tool_config.function_calling_config.allowed_function_names
        self.assertEqual(allowed, ["submit_matches"])

    def test_falls_back_to_another_model_when_rate_limited(self):
        used = []

        def generate(model, **kwargs):
            used.append(model)
            if len(used) == 1:
                raise errors.ClientError(429, {"error": {"message": "quota"}})
            return "ok"

        with patch.object(agent.client.models, "generate_content", generate):
            self.assertEqual(agent.call_model([], None)[0], "ok")
        self.assertEqual(len(set(used)), 2)


if __name__ == "__main__":
    unittest.main()
