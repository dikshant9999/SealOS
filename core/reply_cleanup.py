"""Remove habits the model keeps despite its instructions: "$" signs the user never used, **bold** and *italic* markers, emojis
(Seal's replies are meant to be spoken), and sign-offs such as "Let me know if you need anything else!" at the
end of a reply.

Replies stream to the user piece by piece, so the cleaner works on a stream: text is passed on as soon as
it cannot turn into something to remove. Only a sentence that starts like a sign-off is held back, and it
is dropped only if nothing but other sign-offs follows it.
"""

import re

from core.prompt_builder import detect_reply_style

_SIGN_OFFS = (
    "let me know", "feel free to", "hope this helps", "i hope this helps", "hope that helps", "i hope that helps",
    "if you have any", "if you need any", "if you need anything", "if you'd like", "if you would like",
    "is there anything else", "anything else i can", "happy to help",
    # Service-desk lines and offers to do physical things: Seal talks like a friend and has no body.
    "how can i assist", "how may i assist", "how can i help you", "how may i help you", "what can i do for you",
    "would you like me to fetch", "would you like me to bring", "would you like me to get you", "would you like me to grab",
    "would you like me to pass", "would you like me to hand", "do you want me to fetch", "do you want me to bring",
    "do you want me to grab", "shall i fetch", "shall i bring", "shall i get you", "shall i grab", "i can fetch", "i can bring",
)
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
_CURRENCY_WORDS = re.compile(r"\$|\b(?:dollars?|usd|bucks)\b", re.IGNORECASE)
_DOLLAR_BEFORE_NUMBER = re.compile(r"\$(?=\d)")
# "**" touching a word on one side is bold markup; "2 ** 3" (power) has spaces on both sides and stays.
_BOLD = re.compile(r"\*\*(?=\S)|(?<=\S)\*\*")
# A single "*" touching a word is *italic* markup; "2 * 3" and "2*3" (multiplication) stay.
_ITALIC = re.compile(r"(?<![\s\d*])\*(?![\d*])|(?<![\d*])\*(?=[^\s\d*])")
# Emojis cannot be spoken; feelings belong in the words.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")
_HELD_TAIL = re.compile(r"(?:[.!?][\"')\]]*|\*{0,2}\$|\*{1,2}|`{1,3}[\w+-]*)?$")
# A Markdown code block cannot be spoken: in spoken mode the ``` lines (and inline backticks) are dropped, the text stays.
_CODE_FENCE = re.compile(r"`{3,}[\w+-]*[ \t]*\n?|`")
# What the next piece may still change: a dash (and the space before it), or the opener of "I'm JARVIS" /
# "Seal, your personal AI assistant" before the rest of the phrase has arrived.
_PHRASE_TAIL = re.compile(r"(?:(?:\b(?:i'm|i am|im|this is|my name is|call me|i go by|seal|your)\b|\s*[—–])[^\n]{0,60})?$",
                          re.IGNORECASE)

# Seal is always Seal: a model that slips into another character's name when speaking about itself is corrected.
_OTHER_NAMES = r"(?:j\.?a\.?r\.?v\.?i\.?s\.?|friday|edith|alexa|siri|cortana|bixby|google assistant|chatgpt|gemini|qwen)"
_SELF_NAME = re.compile(r"\b(i'm|i am|im|this is|my name is|call me|i go by)\s+" + _OTHER_NAMES + r"(?![\w])", re.IGNORECASE)
# "I'm Seal, your personal AI assistant": Seal is a friend, not a service.
_SERVICE_TITLE = re.compile(
    r"(\bseal)\s*,?\s*(?:and\s+)?(?:i'm |i am |as )?your\s+(?:(?:own|personal|trusty|loyal|virtual|digital|local|friendly|helpful)\s+)+"
    r"(?:AI\s+|artificial intelligence\s+)?(?:assistant|helper|butler|servant)\b", re.IGNORECASE)
# "I'm just the AI assistant here to help you", "I'm your personal AI assistant": Seal is Seal, not a role. And "As your personal
# AI assistant, ..." or a bare "your personal AI assistant" becomes Seal.
_ADJECTIVES = r"(?:(?:own|personal|trusty|loyal|virtual|digital|local|friendly|helpful|dedicated|faithful)\s+)"
_ROLE = (r"\b(i'm|i am|im)\s+(?:(?:just|only|simply|merely)\s+)?(?:(?:your|the|a|an)\s+)?" + _ADJECTIVES + r"*"
         r"(?:(?:AI|artificial intelligence|language model|voice)\s+)?(?:assistant|helper|butler|servant)\b"
         r"(?:\s+(?:right\s+)?here)?(?:\s+to\s+(?:help|assist|serve)(?:\s+(?:you|out))?)?")
_SERVICE_ROLE = re.compile(_ROLE, re.IGNORECASE)
_YOUR_ROLE = re.compile(r"\byour\s+" + _ADJECTIVES + r"+(?:(?:AI|artificial intelligence)\s+)?(?:assistant|helper|butler|servant)\b", re.IGNORECASE)
# An em or en dash is not speakable and not how a friend writes: a comma, or a full stop before a new sentence.
_DASH = re.compile(r"\s*[—–]\s*(\S?)")
# A dash between two numbers is a range ("6–12 minutes"): said aloud it is "6 to 12", not "6, 12".
_NUMBER_RANGE = re.compile(r"(?<=\d)\s*[—–]\s*(?=\d)")


def _dash(match: re.Match) -> str:
    following = match.group(1)
    if not following:
        return "."
    new_sentence = following.isupper() and not re.match(r"I\b", match.string[match.end(1) - 1:])
    return (". " if new_sentence else ", ") + following


def _tidy(text: str) -> str:
    text = _SELF_NAME.sub(lambda m: m.group(1) + " Seal", text)
    text = _SERVICE_TITLE.sub(r"\1", text)
    text = _SERVICE_ROLE.sub(lambda m: m.group(1) + " Seal", text)
    text = _YOUR_ROLE.sub("Seal", text)
    return _DASH.sub(_dash, text)

# In Hindi and Hinglish Seal always says "aap" to the user; the models sometimes slip into "tum" anyway.
_DEVANAGARI = chr(0x0900) + "-" + chr(0x097F)
_TUM_TO_AAP = {
    "tumhara": "aapka", "tumhare": "aapke", "tumhari": "aapki", "tumhe": "aapko", "tumhein": "aapko", "tumhen": "aapko",
    "tumko": "aapko", "tumne": "aapne", "tumse": "aapse", "tumpe": "aap par", "tumpar": "aap par", "tum": "aap",
    "tera": "aapka", "tere": "aapke", "teri": "aapki", "tujhe": "aapko", "tujhko": "aapko", "tujhse": "aapse",
    "तुम्हारा": "आपका", "तुम्हारे": "आपके", "तुम्हारी": "आपकी", "तुम्हें": "आपको", "तुम्हे": "आपको", "तुमको": "आपको",
    "तुमने": "आपने", "तुमसे": "आपसे", "तुम": "आप", "तेरा": "आपका", "तेरे": "आपके", "तेरी": "आपकी", "तुझे": "आपको",
}
_TUM = re.compile(r"(?<![\w" + _DEVANAGARI + r"])(" + "|".join(sorted(_TUM_TO_AAP, key=len, reverse=True)) + r")(?![\w" + _DEVANAGARI + r"])",
                  re.IGNORECASE)
# The end of a word that may continue in the next piece ("tum" + "hara").
_WORD_TAIL = re.compile(r"[\w" + _DEVANAGARI + r"]+$")


def _to_aap(text: str) -> str:
    def replace(match: re.Match) -> str:
        word = _TUM_TO_AAP[match.group(1).lower()]
        return word[0].upper() + word[1:] if match.group(1)[0].isupper() else word
    # "Aap, tum mujhe ..." would become "Aap, aap mujhe ...".
    return re.sub(r"\b(aap),? aap\b", r"\1", _TUM.sub(replace, text), flags=re.IGNORECASE)


def _starts_like_sign_off(text: str) -> bool:
    """True if this sentence start could still become a sign-off as more text arrives."""
    start = text.lstrip().lower()
    return any(phrase.startswith(start) or start.startswith(phrase) for phrase in _SIGN_OFFS)


def _is_sign_off(sentence: str) -> bool:
    start = sentence.strip().lower()
    return any(start.startswith(phrase) for phrase in _SIGN_OFFS)


class ReplyCleaner:
    def __init__(self, message: str, spoken: bool = False):
        self.spoken = spoken  # voice mode: no Markdown code blocks reach the screen or the speaker
        self.strip_dollars = not _CURRENCY_WORDS.search(message)
        self.respectful = detect_reply_style(message) is not None  # Hindi or Hinglish: "aap", never "tum"
        self._pending = ""  # text not yet passed on
        self._held = ""  # complete sign-off sentences that may still be followed by real content
        self._sentence_started = False  # the current sentence's start was already passed on
        self._released_any = False
        self._last = " "  # the last character passed on, so markup at a piece boundary is still recognised

    def _out(self, text: str) -> str:
        # The last character already passed on is put in front, so markup or a number range split over two pieces is seen.
        text = _NUMBER_RANGE.sub(" to ", _ITALIC.sub("", _BOLD.sub("", self._last + text)))[1:]
        text = _tidy(_EMOJI.sub("", text))
        if self.spoken:
            text = _CODE_FENCE.sub("", text)
        if self.strip_dollars:
            text = _DOLLAR_BEFORE_NUMBER.sub("", text)
        if self.respectful:
            text = _to_aap(text)
        if text.strip():
            self._released_any = True
        self._last = text[-1:] or self._last
        return text

    def feed(self, piece: str) -> str:
        self._pending += piece
        out = []
        while True:
            boundary = _SENTENCE_END.search(self._pending)
            if boundary is None:
                break
            sentence, self._pending = self._pending[:boundary.end()], self._pending[boundary.end():]
            if not self._sentence_started and _is_sign_off(sentence) and (self._released_any or any(map(str.strip, out))):
                self._held += sentence
            else:
                out.append(self._held + sentence)
                self._held = ""
            self._sentence_started = False
        if self._pending and (self._sentence_started or not _starts_like_sign_off(self._pending)):
            # Keep back what the next piece may change: a "$" before a number, half of "**", or a sentence end.
            keep = max((found.group() for tail in (_HELD_TAIL, _PHRASE_TAIL) if (found := tail.search(self._pending))), key=len)
            if self.respectful and not keep and (word := _WORD_TAIL.search(self._pending)):
                keep = word.group()  # a word cut in half cannot be checked for "tum" yet
            text, self._pending = self._pending[:len(self._pending) - len(keep)], keep
            if text.strip() or not self._held:
                out.append(self._held + text)
                self._held = ""
                self._sentence_started = self._sentence_started or bool(text.strip())
            else:
                self._pending = text + keep  # only spaces after a held sign-off: wait for more
        return self._out("".join(out))

    def finish(self) -> str:
        """Release what is left at the end of the reply; trailing sign-offs are dropped."""
        rest, held = self._pending, self._held
        self._pending = self._held = ""
        if not rest.strip() or (not self._sentence_started and self._released_any and _is_sign_off(rest)):
            return self._out("")
        return self._out(held + rest)


def clean_reply(reply: str, message: str, spoken: bool = False) -> str:
    cleaner = ReplyCleaner(message, spoken)
    return (cleaner.feed(reply) + cleaner.finish()).strip()
