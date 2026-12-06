import sys
import types
from collections import Counter

import numpy as np
import pytest

from module1_knowledge_graph.catalog import load_course_catalog
from module3_student_model import StudentModelEngine
from module3_student_model.profiles import StudentProfile
from module4_planner.models import ActionDecision
from module6_genai.agents import StudentAgent, TAAgent, TeacherAgent
from module6_genai.classroom import GenAIClassroom
from module6_genai.grounding import GENERIC_WRONG, CourseContext
from module6_genai.llm import TemplateBackend, make_backend
from shared.schema import ActionType, Event, EventType, Intent

CATALOG = load_course_catalog()
CTX = CourseContext(CATALOG)


@pytest.fixture(scope="module")
def lesson():
    return GenAIClassroom(scenario="confident_wrong", n_students=12, seed=0, time_budget=20).run()


# ---------------------------------------------------------------- grounding
def test_quiz_item_uses_definition_and_misconceptions():
    item = CTX.quiz_item("Path_Cost", step=1)
    correct = [o for o in item.options if o.correct]
    assert len(correct) == 1 and correct[0].text == CTX.facts("Path_Cost").description
    assert {o.misconception_id for o in item.options if o.misconception_id} == {"g_is_remaining_cost", "g_is_last_edge"}
    assert item.option_for(False, "g_is_last_edge").misconception_id == "g_is_last_edge"
    assert item.option_for(False, None).text == GENERIC_WRONG
    assert item.option_for(True, None).correct


def test_grounding_accepts_course_talk_and_rejects_off_topic_or_false_claims():
    good = f"Let's work through '{CTX.example('Heuristic')}'. The key idea: {CTX.facts('Heuristic').description}"
    assert CTX.is_grounded(good, "Heuristic")
    assert not CTX.is_grounded("Photosynthesis converts sunlight into chemical energy in plants.", "Heuristic")
    claim = "The heuristic is the cost already paid to reach the node."
    assert CTX.asserts_misconception(claim, ["Heuristic"]) == ["h_is_cost_paid"]
    refutation = "A common mistake is to think the heuristic is the cost already paid. That is not right."
    assert CTX.asserts_misconception(refutation, ["Heuristic"]) == []


def test_quoting_a_correct_definition_is_not_a_misconception():
    text = f"s04: {CTX.facts('AI_Foundations').description}"
    assert CTX.asserts_misconception(text, ["AI_Foundations"]) == []


# ------------------------------------------------------------------ students
def _agent(archetype="confident_wrong", confidence=0.9):
    profile = StudentProfile(student_id="s01", archetype=archetype, confidence=confidence)
    return StudentAgent(profile, CTX, TemplateBackend(), np.random.default_rng(0))


def test_student_answer_keeps_the_simulators_wrong_choice():
    item = CTX.quiz_item("Path_Cost")
    ev = Event(student_id="s01", concept_id="Path_Cost", type=EventType.QUIZ_ANSWER, correct=False,
               chosen_misconception="g_is_remaining_cost", stated_confidence=0.95)
    text = _agent().answer_text(ev, item, truly_known=False)
    letter = item.option_for(False, "g_is_remaining_cost").letter
    assert f"({letter})" in text and "definitely" in text  # confident and wrong


def test_lucky_guess_is_voiced_as_a_guess():
    item = CTX.quiz_item("BFS")
    ev = Event(student_id="s01", concept_id="BFS", type=EventType.QUIZ_ANSWER, correct=True, stated_confidence=0.3)
    assert "guess" in _agent("struggling", 0.3).answer_text(ev, item, truly_known=False)


# ------------------------------------------------------------ teacher and TAs
def test_ta_reports_recurring_misconception_and_teacher_aims_at_it():
    ta = TAAgent("TA1", CTX, TemplateBackend())
    ta.students = ["s01", "s02", "s03"]
    events = [
        Event(student_id=s, concept_id="Path_Cost", type=EventType.QUIZ_ANSWER, correct=False,
              chosen_misconception="g_is_remaining_cost")
        for s in ("s01", "s02")
    ]
    ta.observe(events)
    reports = ta.report("Path_Cost", step=5)
    assert reports and reports[0].misconception_id == "g_is_remaining_cost"
    assert all(s in ta.report_text(reports[0]) for s in ("s01", "s02"))
    assert ta.report("Path_Cost", step=6) == []  # cooldown: no repeated report straight away

    teacher = TeacherAgent(CTX, TemplateBackend())
    teacher.receive_report(reports[0])
    engine = StudentModelEngine(CATALOG, ["s01", "s02", "s03"])
    decision = ActionDecision(ActionType.EXAMPLE, "Path_Cost", rationale="planner")
    refined = teacher.refine(decision, engine)
    assert refined.target_misconception == "g_is_remaining_cost"
    assert "reported by TAs" in refined.rationale
    turns, _ = teacher.present(refined, engine, step=6)
    assert "common mistake" in turns[0].text.lower()

    no_refine = TeacherAgent(CTX, TemplateBackend(), refine_targets=False)
    no_refine.receive_report(reports[0])
    assert no_refine.refine(decision, engine).target_misconception is None


def test_teacher_asks_for_detail_on_incomplete_question():
    teacher = TeacherAgent(CTX, TemplateBackend())
    engine = StudentModelEngine(CATALOG, ["s01"])
    q = Event(student_id="s01", concept_id="UCS", type=EventType.QUESTION, intent=Intent.UNCLEAR,
              text="What should I do here?", voluntary=True)
    [turn] = teacher.respond([q], engine, step=1)
    assert "which part is unclear" in turn.text


def test_teacher_checks_dominance():
    teacher = TeacherAgent(CTX, TemplateBackend())
    turns = [teacher.dominance_turn(Counter({"s05": 1, f"s1{i}": 1}), i, "BFS") for i in range(3)]
    assert turns[:2] == [None, None] and turns[2] is not None and "s05" in turns[2].text
    even = TeacherAgent(CTX, TemplateBackend())
    assert all(even.dominance_turn(Counter({f"s0{i}": 1, f"s1{i}": 1}), i, "BFS") is None for i in range(5))


# ------------------------------------------------------------------ the lesson
def test_lesson_has_all_agent_roles_and_a_report(lesson):
    roles = Counter(t.role for t in lesson.transcript)
    assert {"teacher", "ta", "student", "evaluator"} <= set(roles)
    assert 0.0 <= lesson.metrics["known"] <= 1.0
    r = lesson.report
    assert r["grounding"] > 0.9 and r["ungrounded_utterances"] == 0
    assert set(r["gain_by_archetype"]) >= {"confident_wrong"}
    assert r["narrative"]


def test_every_teacher_action_carries_a_rationale(lesson):
    first_teacher_turn = {}
    for t in lesson.transcript:
        if t.role == "teacher" and t.step not in first_teacher_turn:
            first_teacher_turn[t.step] = t
    assert all(t.meta.get("rationale") for t in first_teacher_turn.values() if t.kind in ("say", "explain", "ask"))


def test_lessons_are_reproducible():
    a = GenAIClassroom(scenario="quiet_knowers", n_students=8, seed=3, time_budget=8).run()
    b = GenAIClassroom(scenario="quiet_knowers", n_students=8, seed=3, time_budget=8).run()
    assert [t.text for t in a.transcript] == [t.text for t in b.transcript]
    assert a.metrics == b.metrics


@pytest.mark.parametrize("policy", ["heuristic", "rl"])
def test_other_policies_drive_the_agents(policy):
    res = GenAIClassroom(scenario="small_group_behind", n_students=8, seed=1, time_budget=8, policy_name=policy).run()
    assert res.metrics["steps"] > 0


def test_save_markdown_and_json(lesson, tmp_path):
    assert "Teacher" in lesson.save(tmp_path / "t.md").read_text()
    assert '"transcript"' in lesson.save(tmp_path / "t.json").read_text()


# ---------------------------------------------------------------- backends
def _fake_anthropic(reply: str, stop_reason: str = "end_turn"):
    mod = types.ModuleType("anthropic")
    for name in ("APIStatusError", "APIConnectionError", "RateLimitError", "AuthenticationError"):
        setattr(mod, name, type(name, (Exception,), {}))

    class Messages:
        calls = 0

        def create(self, **kwargs):
            Messages.calls += 1
            assert kwargs["model"] == "claude-opus-5-5"
            block = types.SimpleNamespace(type="text", text=reply)
            return types.SimpleNamespace(stop_reason=stop_reason, content=[block])

    client = types.SimpleNamespace(beta=types.SimpleNamespace(messages=Messages()))
    return mod, client, Messages


def test_claude_backend_uses_reply_only_when_it_passes_validation(monkeypatch):
    from module6_genai.llm import ClaudeBackend

    mod, client, messages = _fake_anthropic("Here is a rephrased line about BFS.")
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    backend = ClaudeBackend(client=client)
    assert backend.generate("teacher", "sys", "p", "fallback") == "Here is a rephrased line about BFS."
    assert backend.generate("teacher", "sys", "p2", "fallback", lambda t: False) == "fallback"
    assert backend.stats.generated == 1 and backend.stats.rejected == 1

    mod, client, _ = _fake_anthropic("", stop_reason="refusal")
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    refused = ClaudeBackend(client=client)
    assert refused.generate("student", "sys", "p", "fallback") == "fallback"
    assert refused.stats.errors == 1


def test_claude_backend_respects_call_cap(monkeypatch):
    from module6_genai.llm import ClaudeBackend

    mod, client, messages = _fake_anthropic("ok")
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    backend = ClaudeBackend(client=client, max_calls=2)
    outs = [backend.generate("t", "s", f"p{i}", "fb") for i in range(4)]
    assert outs == ["ok", "ok", "fb", "fb"]


def test_make_backend_defaults_offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert make_backend().name == "template"
    assert make_backend("auto").name == "template"
    with pytest.raises(ValueError):
        make_backend("gpt")
