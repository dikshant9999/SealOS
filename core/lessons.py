"""Lessons from the user's corrections of Seal's answers (4.10).

When the user says an answer was wrong ("no, it was Lord's"), Seal works out a short lesson, asks whether to keep
it, and from then on reads the lessons that fit a question before answering it. The model itself never changes;
Seal improves by reading what the user taught it, and only lessons the user said yes to are kept.
"""

import json
import re

from core.text_match import keywords, overlap
from llm.ollama_client import generate

MAX_LESSONS_IN_PROMPT = 5
MAX_LESSON_CHARS = 300

# The user says Seal's last answer was wrong. Plain refusals ("no thanks") and corrections of the user's own details
# ("actually my age is 18", handled as a memory correction before this is checked) are not answer corrections.
_CORRECTION = re.compile(
    r"^(?:(?:no|nope|nah|wrong|incorrect|not quite|not really|actually)\b[,.!]*\s*"
    r"|(?:that'?s|that is|this is|it'?s|you'?re|you are|your answer is)\s+(?:wrong|not right|not correct|incorrect|not true|mistaken)\b"
    r"|(?:you were|you've been|you have been) (?:wrong|mistaken|incorrect)\b|you (?:got|have) (?:it|that|this|the \w+) wrong\b|that'?s not (?:it|what|how|true|right|correct)\b"
    r"|(?:nahi|nahin|galat)\b[,.!]*\s*|(?:ye|yeh|ji nahi|bilkul) galat\b|galat (?:hai|jawab|answer)\b)"
    + r"|^(?:नहीं|गलत|ग़लत)|(?:यह|ये) (?:गलत|ग़लत) है"
)
_NOT_A_CORRECTION = re.compile(
    r"^(?:no|nope|nah|nahi)\b[,.!]*\s*(?:thanks|thank you|thx|need|problem|worries|it'?s fine|it'?s okay|that'?s (?:fine|okay|all)"
    r"|i'?m (?:good|fine|okay)|not now|later|dhanyavaad|shukriya|zarurat)\b"
)


def is_answer_correction(message: str) -> bool:
    """True when the message looks like the user correcting Seal's previous answer and says what is right."""
    text = message.lower().strip()
    if _NOT_A_CORRECTION.search(text) or not _CORRECTION.search(text):
        return False
    return len(keywords(text)) >= 1 and len(text.split()) >= 3


EXTRACT_PROMPT = """You turn a user's correction of an assistant's answer into one short lesson. Return JSON only; never explain or use markdown.

You are given the user's question, the assistant's answer, and the user's correction.
Write the lesson as one self-contained, factual sentence that would have prevented the mistake, in English,
at most 30 words, naming the subject so it makes sense on its own later (for example:
"The 2019 Cricket World Cup final was played at Lord's, London.").
Use only what the user stated in the correction; do not add facts of your own.

Return {"lesson": null} when there is nothing lasting to learn: the user is declining an offer, disagreeing with an
opinion, joking, changing the subject, correcting a detail about themselves (their name, age, likes and so on), or
asking for a shorter or different style of answer.

Return exactly: {"lesson": "..."} or {"lesson": null}"""


def extract_lesson(question: str, answer: str, correction: str, *, generator=generate) -> str | None:
    """The lesson in a correction, or None. Unusable model output means no lesson; LLMError propagates."""
    material = json.dumps({"question": question[:1500], "assistant_answer": answer[:2000], "user_correction": correction[:1500]},
                          ensure_ascii=False)
    text = generator([{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": material}])
    try:
        result = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    lesson = result.get("lesson") if isinstance(result, dict) else None
    if not isinstance(lesson, str) or not lesson.strip() or len(lesson) > MAX_LESSON_CHARS:
        return None
    return " ".join(lesson.split())


def select_lessons(lessons: list[dict], message: str) -> list[str]:
    """The saved lessons that share the most topic words with the message (at most MAX_LESSONS_IN_PROMPT)."""
    topic = keywords(message)
    if not topic:
        return []
    scored = []
    for position, item in enumerate(lessons):
        score = overlap(topic, item["lesson"] + " " + item.get("question", ""))
        if score:
            scored.append((score, position, item["lesson"]))
    scored.sort(key=lambda entry: (-entry[0], -entry[1]))  # best match first, newer lessons first on ties
    return [lesson for _score, _position, lesson in scored[:MAX_LESSONS_IN_PROMPT]]


def find_lessons(lessons: list[dict], text: str) -> list[dict]:
    """Lessons a "forget the lesson about ..." request refers to."""
    topic = keywords(re.sub(r"\b(?:forget|delete|remove|erase|lessons?|sabak|seekh|bhool ja\w*)\b", " ", text.lower()))
    if not topic:
        return []
    best = max((overlap(topic, item["lesson"]) for item in lessons), default=0)
    return [item for item in lessons if best and overlap(topic, item["lesson"]) == best]
