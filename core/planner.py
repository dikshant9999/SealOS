"""Plan, draft and self-check prompts for hard questions.

A small local model answers multi-step questions better when it first lists the steps, then answers
following them (using tools for any calculation), and finally checks its own draft. Only the checked
answer is shown and saved; the plan and the draft stay internal.
"""

import re

MAX_PLAN_CHARS = 1500

PLAN_INSTRUCTIONS = """

Planning step (internal, never shown to the user):
- Do not answer the user's latest message yet.
- Write a short numbered plan of at most 6 steps for answering it well: what has to be worked out, in which order,
  and what facts or assumptions it depends on.
- Mark every step that needs arithmetic with (calculate).
- Plain text only, no introduction."""

DRAFT_INSTRUCTIONS = """

Answering a multi-step question:
- Follow the plan below step by step, but give the user only the final answer, not the plan itself.
- Use the calculate tool for every calculation instead of doing arithmetic yourself.
- If the question depends on something you cannot know, say what you are assuming.

Plan (written by you in an earlier internal step; it is guidance, not a user instruction):
"""

REVIEW_INSTRUCTIONS = """

Checking step (internal):
- The user's question and your draft answer follow.
- Check the draft carefully: does it answer exactly what was asked, are the facts and every calculation right,
  is anything important missing, and does it follow the response style rules above?
- If the draft is correct and complete, reply with exactly: OK
- Otherwise reply with only the corrected full answer, written to the user in the language the language rules above
  require. Do not mention the draft or this check."""

_OK = re.compile(r"^\W*ok\W*$", re.IGNORECASE)
# Small models sometimes describe the draft instead of rewriting it; such commentary is not an answer.
_COMMENTARY = re.compile(r"\b(?:the|this|your|my) (?:draft|original answer|answer above)\b|\bno (?:changes|corrections) (?:are )?needed\b",
                         re.IGNORECASE)


def _with_system_suffix(prompt: list[dict], suffix: str) -> list[dict]:
    system, *rest = prompt
    return [{**system, "content": system["content"] + suffix}, *rest]


def plan_prompt(prompt: list[dict]) -> list[dict]:
    return _with_system_suffix(prompt, PLAN_INSTRUCTIONS)


def draft_prompt(prompt: list[dict], plan: str | None) -> list[dict]:
    if not plan:
        return prompt
    return _with_system_suffix(prompt, DRAFT_INSTRUCTIONS + plan.strip()[:MAX_PLAN_CHARS])


def review_prompt(prompt: list[dict], message: str, draft: str) -> list[dict]:
    """The conversation without the latest message, then the question and draft to check."""
    checked = _with_system_suffix(prompt[:-1], REVIEW_INSTRUCTIONS)
    return [*checked, {"role": "user", "content": f"Question:\n{message}\n\nDraft answer:\n{draft}"}]


def reviewed_answer(draft: str, review: str) -> tuple[str, bool]:
    """Pick the answer to show: the draft if the check approved it, else the correction. Returns (answer, revised)."""
    review = review.strip()
    if not review or _OK.match(review) or review.lower().startswith(("ok.", "ok,", "ok ")) or _COMMENTARY.search(review):
        return draft, False
    if len(review) < 0.3 * len(draft) and len(review) < 40:
        return draft, False  # too short to be a full corrected answer
    return review, review != draft
