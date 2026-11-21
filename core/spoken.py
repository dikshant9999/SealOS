"""Short answers for voice mode.

The prompt asks the model for one or two short sentences, but small models ignore length rules, so this module is the
safety net: ``shorten`` cuts a finished reply to its first two sentences (three when they are very short), and
``SpokenTrimmer`` does the same on a stream, telling the caller to stop generating once the cut is reached.
A longer answer is allowed only when the user asked for one (``wants_long_answer``).
"""

import re

SHORT_SENTENCES = 2
VERY_SHORT_WORDS = 12  # two sentences of fewer words than this leave room for a third

OFFER_ENGLISH = "Want the details?"
OFFER_HINDI = "क्या विस्तार से बताऊँ?"
OFFER_HINGLISH = "Details bataun?"

_CLOSERS = "\"')]”’"
_END_MARK = "[.!?।॥]"
# A word before a full stop that does not end a sentence: titles, "e.g.", "vs.", initials ("J. K. Rowling", "U.S.").
_ABBREVIATIONS = frozenset("""
mr mrs ms dr prof sr jr st mt vs etc eg ie approx est no nos fig vol inc ltd co corp dept gen col capt lt sgt rev hon gov sen rep
jan feb mar apr jun jul aug sep sept oct nov dec mon tue tues wed thu thur thurs fri sat sun
""".split())
_LAST_WORD = re.compile(r"([^\W\d_](?:[\w.]*))\.$")
_NUMBERED_ITEM = re.compile(r"(?:^|\s)\d{1,2}\.$")
_OFFER = re.compile(
    r"(?:want|would you like|do you want|shall i (?:go on|give|tell))\b[^.!?\n]*\b(?:details?|more|detail|explain|full)\b[^.!?\n]*\?\s*$"
    r"|विस्तार से बताऊँ|विस्तार से बताऊं|और बताऊँ|और बताऊं|details bataun|aur bataun",
    re.IGNORECASE,
)


def _is_boundary(text: str, end: int) -> bool:
    """Whether the sentence mark ending at ``end`` (exclusive) really ends a sentence, not an abbreviation or number."""
    head = text[:end]
    if head[-1] in "!?।॥":
        return True
    stripped = head.rstrip(_CLOSERS)
    if not stripped.endswith("."):
        return True  # a quote or bracket after the mark: the mark itself decided it above
    before = stripped[:-1]
    if _NUMBERED_ITEM.search(stripped):
        return False  # "1." of a numbered list
    if before and before[-1].isdigit():
        return True  # "in 2026." ends a sentence; "3.5" never has a space after its dot, so it never gets here
    word = _LAST_WORD.search(stripped)
    if word:
        token = word.group(1).lower().replace(".", "")
        if len(token) == 1 or word.group(1).count(".") >= 1 or token in _ABBREVIATIONS:
            return False  # "J." / "U.S." / "Dr."
    return True


def _sentence_ends(text: str) -> list[int]:
    """End positions (after the mark and its closing quote) of the sentences that are certainly complete: a boundary
    counts only once the next sentence has started, because only then is it clear the text did not go on ("3. 5 ...")."""
    ends = []
    for match in re.finditer(_END_MARK + "+[" + re.escape(_CLOSERS) + "]*", text):
        after = text[match.end():]
        if not after[:1].isspace() and after != "":
            continue  # "3.5", "example.com": the mark is inside a word
        rest = after.lstrip()
        if not rest:
            continue  # nothing after it yet (or at all): not a cut point
        if not _is_boundary(text, match.end()):
            continue
        if match.group()[0] == "." and rest[0].islower():
            continue  # "approx. five": a lower-case word continues the sentence
        ends.append(match.end())
    return ends


def _allowed_sentences(text: str, ends: list[int]) -> int:
    """Two sentences, or three when the first two together are very short."""
    if len(ends) >= SHORT_SENTENCES and len(text[:ends[SHORT_SENTENCES - 1]].split()) < VERY_SHORT_WORDS:
        return SHORT_SENTENCES + 1
    return SHORT_SENTENCES


LONG_WORDS = 120


def _cut_point(text: str, long_answer: bool = False) -> int | None:
    """Where to cut ``text`` (position after its last kept sentence), or None when it is short enough already.
    A long answer (the user asked for detail) is cut after the last sentence that keeps it within about 120 words."""
    ends = _sentence_ends(text)
    if long_answer:
        kept = [end for end in ends if len(text[:end].split()) <= LONG_WORDS]
        if len(kept) < len(ends):
            return kept[-1] if kept else ends[0]
        return None
    allowed = _allowed_sentences(text, ends)
    return ends[allowed - 1] if len(ends) >= allowed else None


def offer_for(style: str | None) -> str:
    return {"devanagari": OFFER_HINDI, "hinglish": OFFER_HINGLISH}.get(style, OFFER_ENGLISH)


def is_offer(text: str) -> bool:
    """The text already ends with an offer of more detail."""
    return bool(_OFFER.search(text.strip()))


OFFER_MIN_WORDS = 15  # a cut-off reply shorter than this is chat ("I'm fine, thanks. Nice to talk."), not something with more to tell


def with_offer(kept: str, style: str | None) -> str:
    kept = kept.rstrip()
    return kept if is_offer(kept) or len(kept.split()) < OFFER_MIN_WORDS else f"{kept} {offer_for(style)}"


def _needless_offer(text: str, complete: bool) -> tuple[int | None, bool]:
    """(where a needless offer starts, whether more text is needed to tell).

    The model adds "Want the details?" to almost every answer, even "The capital of Australia is Canberra." An offer
    straight after one short, complete answer is dropped: there is nothing more the user is waiting for.
    ``complete`` is false while the reply is still arriving, so its last sentence may not have ended yet."""
    ends = _sentence_ends(text)
    if not ends or len(text[:ends[0]].split()) >= OFFER_MIN_WORDS:
        return None, False
    if len(ends) == 1 and not complete:
        return None, True  # the second sentence is still arriving: it may turn out to be an offer
    second = text[ends[0]:ends[1]] if len(ends) > 1 else text[ends[0]:]
    return (ends[0] if is_offer(second) else None), False


def shorten(text: str, style: str | None = None, long_answer: bool = False) -> str:
    """The first two sentences of a spoken reply (three if very short), with a short offer of the rest.
    With ``long_answer`` the reply is only kept within about 120 words, at a sentence end."""
    if not long_answer:
        offer_at, _ = _needless_offer(text, complete=True)
        if offer_at is not None:
            return text[:offer_at].rstrip()
    cut = _cut_point(text, long_answer)
    if cut is None:
        return text
    return text[:cut].rstrip() if long_answer else with_offer(text[:cut], style)


class SpokenTrimmer:
    """Passes streamed text on to ``emit`` until the short answer is complete; ``done`` is then true and the caller should
    stop generating. The offer of more detail is added at the cut."""

    def __init__(self, emit, style: str | None = None, long_answer: bool = False):
        self.emit, self.style, self.long_answer = emit, style, long_answer
        self.done = False
        self._full, self._sent = "", 0

    def feed(self, piece: str) -> None:
        if self.done or not piece:
            return
        self._full += piece
        if not self.long_answer:
            offer_at, undecided = _needless_offer(self._full, complete=False)
            if offer_at is not None:  # a short answer and then an offer: the answer is all that is said
                self.done = True
                self._emit_up_to(len(self._full[:offer_at].rstrip()))
                return
            if undecided:  # hold the second sentence back until it is clear whether it is such an offer
                self._emit_up_to(len(self._full[:_sentence_ends(self._full)[0]].rstrip()))
                return
        cut = _cut_point(self._full, self.long_answer)
        if cut is not None:
            self.done = True
            tail = self._full[self._sent:cut]
            kept = self._full[:cut]
            offer = "" if self.long_answer or is_offer(kept) or len(kept.split()) < OFFER_MIN_WORDS else " " + offer_for(self.style)
            self.emit(tail.rstrip() + offer)
            self._sent = cut
            return
        # Text up to its last non-space character is safe: a cut can only come after a sentence that has a next one started.
        self._emit_up_to(len(self._full.rstrip()))

    def _emit_up_to(self, position: int) -> None:
        if position > self._sent:
            self.emit(self._full[self._sent:position])
            self._sent = position

    def finish(self) -> None:
        if self.done:
            return
        end = len(self._full)
        if not self.long_answer:
            offer_at, _ = _needless_offer(self._full, complete=True)
            if offer_at is not None:
                end = len(self._full[:offer_at].rstrip())
        self._emit_up_to(end)


_MORE = re.compile(
    r"\b(?:tell me more|more (?:about|details?|info(?:rmation)?)|go on|carry on|keep going|continue|elaborate|expand on"
    r"|in (?:more )?detail|detailed|in depth|in-depth|explain (?:it |this |that )?(?:fully|in full|properly|completely|thoroughly)"
    r"|full(?:y)? explain|fully|step[- ]by[- ]step|walk me through|break it down|the whole (?:story|thing)|everything about"
    r"|(?:a|the|me a|me the)\s+(?:short |long |bedtime )?(?:story|recipe|poem|essay|speech)|story|recipe"
    r"|(?:a |the |me a |me the )?list\b|list (?:of|all|the)|give me (?:all|a list)|all (?:of )?the (?:details|steps|options|ways)"
    r"|aur batao|aur bataiye|vistar se|vistaar se|detail me(?:in)?|poori kahani|kahani|nuskha|step by step)\b"
    r"|और बताओ|और बताइए|और बताएं|विस्तार से|पूरी कहानी|कहानी|विधि|सूची|स्टेप बाय स्टेप|चरण दर चरण",
    re.IGNORECASE,
)
_YES = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|sure|ok|okay|please|go ahead|go on|do it|why not|of course|definitely|yes please|sure thing|"
    r"haan|han|ha|haa|ji|ji haan|haan batao|bilkul|theek hai|हाँ|हां|हा|जी|जी हाँ|बिल्कुल|ठीक है|बताओ|बताइए)(?:\W+(?:please|sure|go ahead|"
    r"tell me|bataiye|batao|do|sir|seal|ok|okay))*\W*$",
    re.IGNORECASE,
)


def wants_long_answer(message: str, previous_answer: str = "") -> bool:
    """The user asked for more than a short answer: "tell me more", "in detail", a story, a recipe, a list, step by step,
    or a yes to Seal's offer of details."""
    if _MORE.search(message):
        return True
    return bool(previous_answer) and is_offer(previous_answer) and bool(_YES.match(message.strip()))



_FOLLOW_UP = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|and|so|yeah|please|can you|could you)\W+)*(?:tell me more|tell me more about (?:it|that|this)|more|more details?|"
    r"go on|carry on|continue|keep going|elaborate|explain (?:more|further)|and then|what else|aur batao|aur bataiye|और बताओ|और बताइए|"
    r"आगे बताओ)(?:\W+(?:please|about (?:it|that|this)|bhai|seal))*\W*$",
    re.IGNORECASE)


def is_follow_up(message: str, previous_answer: str = "") -> bool:
    """The message only asks for more of the last answer ("tell me more", "go on", or a yes to "Want the details?"), so it
    has no topic of its own: it continues the previous question."""
    text = message.strip()
    return bool(_FOLLOW_UP.match(text)) or (bool(previous_answer) and is_offer(previous_answer) and bool(_YES.match(text)))
