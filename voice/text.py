"""Turn Seal's streamed reply into sentences that can be spoken one by one, in the right voice."""

import re

_DEVANAGARI = re.compile("[" + chr(0x0900) + "-" + chr(0x097F) + "]")
_LETTER = re.compile(r"[^\W\d_]")
# A sentence ends at . ! ? or the Hindi full stop, followed by a space, or at a line break.
_SENTENCE_END = re.compile(r"(?<=[.!?" + chr(0x0964) + r"])[\"')\]]*\s+|\n+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKUP = re.compile(r"[*_#`>|~]+")
_LIST_MARK = re.compile(r"(?m)^\s*(?:[-•]|\d+[.)])\s+")
# Very long sentences are split at a comma or semicolon so speech can start sooner.
_LONG = 220


def speakable(text: str) -> str:
    """Text as it should be read aloud: no links, list markers or markdown symbols."""
    text = _URL.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = _MARKUP.sub("", text)
    return " ".join(text.split())


def language_of(text: str) -> str:
    """"hi" when most letters are Devanagari, otherwise "en"."""
    letters = _LETTER.findall(text)
    if not letters:
        return "en"
    hindi = len(_DEVANAGARI.findall(text))
    return "hi" if hindi >= 0.5 * len(letters) else "en"


class SpeechSplitter:
    """Feed text pieces as they stream in; get back complete sentences ready to speak."""

    def __init__(self):
        self._pending = ""

    def feed(self, piece: str) -> list[str]:
        self._pending += piece
        sentences = []
        while True:
            match = _SENTENCE_END.search(self._pending)
            if match is None:
                break
            sentence, self._pending = self._pending[:match.end()], self._pending[match.end():]
            sentences.append(sentence)
        if len(self._pending) > _LONG and (cut := max(self._pending.rfind(", "), self._pending.rfind("; "))) > 40:
            sentences.append(self._pending[:cut + 1])
            self._pending = self._pending[cut + 2:]
        return [text for sentence in sentences if (text := speakable(sentence))]

    def finish(self) -> list[str]:
        rest, self._pending = self._pending, ""
        return [text] if (text := speakable(rest)) else []
