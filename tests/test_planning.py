"""Phase 2: plan, draft and self-check hard questions."""

import pytest

import app
from core import planner
from core.brain import Brain
from llm import ollama_client
from llm.ollama_client import LLMTimeoutError
from memory import manager


@pytest.fixture(autouse=True)
def _no_search_decision(monkeypatch):
    """These tests count the model calls of one answer; the extra "does this need a web search?" call is tested in test_spoken_and_search.py."""
    monkeypatch.setenv("SEALOS_WEB_SEARCH", "off")

HARD = "plan a 3 day trip to Goa"


# ---------------------------------------------------------------- choosing the checked answer

@pytest.mark.parametrize("review", ["OK", "ok.", " OK ", "**OK**", "OK, the draft is correct.", "", "The draft is correct.",
                                    "No changes needed.", "Fine"])
def test_approvals_and_commentary_keep_the_draft(review):
    draft = "Day 1: beaches. Day 2: forts. Day 3: spice farm."
    assert planner.reviewed_answer(draft, review) == (draft, False)


def test_a_correction_replaces_the_draft():
    assert planner.reviewed_answer("It is 25 minutes.", "A football half lasts 45 minutes.") == (
        "A football half lasts 45 minutes.", True)


def test_identical_review_is_not_a_revision():
    assert planner.reviewed_answer("Same answer here.", "Same answer here.") == ("Same answer here.", False)


# ---------------------------------------------------------------- prompts

PROMPT = [{"role": "system", "content": "You are Seal."}, {"role": "user", "content": "earlier"},
          {"role": "assistant", "content": "reply"}, {"role": "user", "content": HARD}]


def test_plan_prompt_adds_instructions_without_touching_the_conversation():
    plan = planner.plan_prompt(PROMPT)
    assert plan[0]["content"].startswith("You are Seal.") and "Planning step" in plan[0]["content"]
    assert plan[1:] == PROMPT[1:] and PROMPT[0]["content"] == "You are Seal."


def test_draft_prompt_carries_a_bounded_plan():
    draft = planner.draft_prompt(PROMPT, "1. Pick beaches\n" * 500)
    assert "Follow the plan" in draft[0]["content"]
    assert len(draft[0]["content"]) < len(PROMPT[0]["content"]) + len(planner.DRAFT_INSTRUCTIONS) + planner.MAX_PLAN_CHARS + 10
    assert planner.draft_prompt(PROMPT, None) == PROMPT


def test_review_prompt_shows_question_and_draft_after_the_history():
    review = planner.review_prompt(PROMPT, HARD, "Day 1...")
    assert "Checking step" in review[0]["content"]
    assert review[1:3] == PROMPT[1:3]
    assert review[-1] == {"role": "user", "content": f"Question:\n{HARD}\n\nDraft answer:\nDay 1..."}


# ---------------------------------------------------------------- the brain

def stage_of(messages):
    system = messages[0]["content"]
    return "plan" if "Planning step" in system else "review" if "Checking step" in system else "draft"


def fake_stages(monkeypatch, *, plan="1. Pick places", draft="Day 1: beaches.", review="OK", tool_calls=(), fail=()):
    calls = []

    def chat(**kwargs):
        stage = stage_of(kwargs["messages"])
        calls.append((stage, kwargs))
        if stage in fail:
            raise ollama_client.httpx.ReadTimeout("slow")
        if stage == "draft" and tool_calls and not any(m.get("role") == "tool" for m in kwargs["messages"]):
            return iter([{"message": {"content": "", "tool_calls": list(tool_calls)}}, {"message": {"content": ""}, "done": True}])
        text = {"plan": plan, "draft": draft, "review": review}[stage]
        if kwargs.get("stream"):
            return iter([{"message": {"content": text}}, {"message": {"content": ""}, "done": True}])
        return {"message": {"content": text}}

    monkeypatch.setattr(ollama_client, "chat", chat)
    return calls


def brain():
    return Brain(extractor=lambda _: {"memories": []})


def test_hard_questions_are_planned_drafted_and_checked(isolated_sealos, monkeypatch):
    calls = fake_stages(monkeypatch)
    shown, status = [], []
    result = brain().respond(HARD, on_text=shown.append, on_status=status.append)
    assert [stage for stage, _ in calls] == ["plan", "draft", "review"]
    assert [kwargs["think"] for _, kwargs in calls] == [False, True, True]
    assert "1. Pick places" in calls[1][1]["messages"][0]["content"]
    assert result.text == "Day 1: beaches." and "".join(shown) == "Day 1: beaches." and result.streamed
    assert result.used_planning and not result.revised and result.used_thinking and len(status) == 1
    assert [m["content"] for m in manager.load_history()] == [HARD, "Day 1: beaches."]


def test_the_check_can_correct_the_draft(isolated_sealos, monkeypatch):
    fake_stages(monkeypatch, draft="Day 1: beaches. Day 2: beaches.", review="Day 1: beaches. Day 2: Old Goa churches. Day 3: Dudhsagar falls.")
    shown = []
    result = brain().respond(HARD, on_text=shown.append)
    assert result.revised and "".join(shown) == result.text and "Dudhsagar" in result.text
    assert manager.load_history()[-1]["content"] == result.text


def test_draft_uses_the_calculator(isolated_sealos, monkeypatch):
    calls = fake_stages(monkeypatch, draft="Each pays 454.67.",
                        tool_calls=[{"function": {"name": "calculate", "arguments": {"expression": "1240 / 3 * 1.1"}}}])
    message = "work out step by step what each of 3 friends pays for a 1240 bill with a 10% tip"
    result = brain().respond(message, on_text=lambda _: None)
    assert result.tools_used == ("calculate",) and result.text == "Each pays 454.67."
    drafts = [kwargs for stage, kwargs in calls if stage == "draft"]
    assert len(drafts) == 2 and "tools" in drafts[0] and drafts[1]["messages"][-1]["role"] == "tool"


def test_a_failed_plan_still_answers(isolated_sealos, monkeypatch):
    calls = fake_stages(monkeypatch, fail=("plan",))
    result = brain().respond(HARD)
    assert result.text == "Day 1: beaches." and result.error is None
    assert "Follow the plan" not in [kwargs for stage, kwargs in calls if stage == "draft"][0]["messages"][0]["content"]


def test_a_failed_check_keeps_the_draft(isolated_sealos, monkeypatch):
    fake_stages(monkeypatch, fail=("review",))
    result = brain().respond(HARD)
    assert result.text == "Day 1: beaches." and not result.revised and result.error is None


def test_a_failed_draft_is_reported_and_not_saved(isolated_sealos, monkeypatch):
    fake_stages(monkeypatch, fail=("draft",))
    result = brain().respond(HARD, on_text=lambda _: pytest.fail("nothing to show"))
    assert result.error == "LLMTimeoutError" and result.text == LLMTimeoutError.user_message
    assert manager.load_history() == []


def test_everyday_questions_are_not_planned(isolated_sealos, monkeypatch):
    calls = fake_stages(monkeypatch)
    status = []
    result = brain().respond("tell me a joke", on_text=lambda _: None, on_status=status.append)
    assert [stage for stage, _ in calls] == ["draft"] and not result.used_planning and status == []


@pytest.mark.parametrize("mode, message, stages", [
    ("off", HARD, ["draft"]), ("on", "tell me a joke", ["plan", "draft", "review"]),
])
def test_planning_setting(isolated_sealos, monkeypatch, mode, message, stages):
    monkeypatch.setenv("SEALOS_PLANNING", mode)
    calls = fake_stages(monkeypatch)
    brain().respond(message)
    assert [stage for stage, _ in calls] == stages


def test_works_with_an_injected_generator(isolated_sealos):
    seen = []

    def generator(messages):
        seen.append(stage_of(messages))
        return {"plan": "1. Think", "draft": "Draft.", "review": "OK"}[stage_of(messages)]

    result = Brain(generator=generator, extractor=lambda _: {"memories": []}).respond(HARD)
    assert seen == ["plan", "draft", "review"] and result.text == "Draft."


def test_terminal_shows_a_status_line_then_the_answer(isolated_sealos, monkeypatch, capsys):
    fake_stages(monkeypatch)
    app.print_reply(brain(), HARD)
    out = capsys.readouterr().out
    assert out.index("(Working this out step by step") < out.index("Seal: Day 1: beaches.")
