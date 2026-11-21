"""Checking a searched answer: every number in it must be in the search results (or in the question, or the clock).

A small model asked for a figure the results do not contain ("what FPS in GTA 6 on an RTX 4050?") makes one up that sounds
right. ``check_numbers`` finds the numbers in the answer that appear nowhere in what it was given, drops the sentences that
carry them, and says so, instead of letting an invented figure through.
"""

import re

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_SENTENCES = re.compile(r"(?<=[.!?।])\s+")
_WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
                 "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                 "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000}
_SMALL = 10  # whole numbers up to this ("two films", "a 5 minute read") are too ordinary to be checked


def _normal(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        token = token.rstrip("0").rstrip(".")
    return token


def numbers_in(text: str) -> set[str]:
    """The numbers in a text, written plainly ("1,200" -> "1200"), including those spelled as words ("sixty" -> "60")."""
    found = {_normal(token) for token in _NUMBER.findall(text)}
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _WORD_NUMBERS:
            found.add(str(_WORD_NUMBERS[word]))
    return found


def _checked(token: str) -> bool:
    plain = _normal(token)
    return not (plain.isdigit() and int(plain) <= _SMALL)


def unsupported_numbers(answer: str, *sources: str) -> list[str]:
    """Numbers in the answer that none of the sources contain."""
    known = set()
    for source in sources:
        known |= numbers_in(source)
    found = []
    for token in _NUMBER.findall(answer):
        plain = _normal(token)
        if _checked(token) and plain not in known and plain not in found:
            found.append(plain)
    return found


def check_numbers(answer: str, web_context: str, message: str, now_text: str = "") -> tuple[str, str]:
    """(the answer without sentences that carry numbers the results do not contain, what happened).

    ``what happened`` is "ok" (nothing changed), "trimmed" (some sentences were dropped) or "nothing" (nothing was left)."""
    bad = set(unsupported_numbers(answer, web_context, message, now_text))
    if not bad:
        return answer, "ok"
    kept = [sentence for sentence in _SENTENCES.split(answer.strip())
            if not any(_normal(token) in bad for token in _NUMBER.findall(sentence))]
    if not kept:
        return "", "nothing"
    return " ".join(kept), "trimmed"
