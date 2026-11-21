"""Number words to digits, for spoken sums: "a million plus one", "two lakh minus fifty thousand", "do sau paanch".

Handles English (up to trillions), the Indian scales (lakh, crore) and Hinglish words (ek, do, teen, sau, hazaar...). Only
runs that contain a number word or a scale are changed, so plain digits and ordinary words are left alone.
"""

import re

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
    # Hinglish
    "ek": 1, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8,
    "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17,
    "atharah": 18, "unnis": 19, "bees": 20, "tees": 30, "chalis": 40, "pachas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_HUNDRED = {"hundred", "sau"}
_SCALES = {"thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
           "million": 1_000_000, "millions": 1_000_000, "crore": 10_000_000, "crores": 10_000_000, "billion": 1_000_000_000,
           "billions": 1_000_000_000, "arab": 1_000_000_000, "trillion": 1_000_000_000_000}
_BIG = set(_SCALES) | _HUNDRED
_TOKEN = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")
_NUMERIC = re.compile(r"\d+(?:\.\d+)?")


def _value(word: str) -> int | None:
    return _UNITS.get(word, _TENS.get(word))


def words_to_digits(text: str) -> str:
    """The text with spoken numbers written as digits; text without number words comes back unchanged."""
    matches = list(_TOKEN.finditer(text))
    words = [match.group().lower() for match in matches]
    pieces, last, index = [], 0, 0
    while index < len(matches):
        word = words[index]
        nxt = words[index + 1] if index + 1 < len(words) else ""
        begins = (_value(word) is not None or word in _BIG or (word in ("a", "do") and nxt in _BIG)
                  or (_NUMERIC.fullmatch(word) and nxt in _BIG))
        if not begins:
            index += 1
            continue
        total, current, position, last_end, used_word = 0.0, 0.0, index, index, False
        while position < len(matches):
            token = words[position]
            ahead = words[position + 1] if position + 1 < len(words) else ""
            if _value(token) is not None:
                current += _value(token)
                used_word = True
            elif token in _HUNDRED:
                current = (current or 1) * 100
                used_word = True
            elif token in _SCALES:
                total += (current or 1) * _SCALES[token]
                current, used_word = 0, True
            elif token == "a" and ahead in _BIG and position == index:
                pass
            elif token == "do" and ahead in _BIG:  # Hindi "do sau" (200); "do" alone is the English verb
                current += 2
                used_word = True
            elif token == "and" and (_value(ahead) is not None or ahead in _BIG) and used_word:
                position += 1
                continue
            elif _NUMERIC.fullmatch(token) and ahead in _BIG:
                current += float(token)
                used_word = True
            else:
                break
            last_end = position
            position += 1
        if not used_word:
            index += 1
            continue
        value = total + current
        pieces.append(text[last:matches[index].start()])
        pieces.append(str(int(value)) if value == int(value) else str(value))
        last = matches[last_end].end()
        index = last_end + 1
    if not pieces:
        return text
    pieces.append(text[last:])
    return "".join(pieces)
