"""Telling that a message is about the camera, seeing, looking, faces or watching, even when speech recognition got words wrong.

The strict phrase lists in core/router.py only match exact sentences ("what do you see" but not "what do you see in front of you"),
and a request that missed them went to the chat model, which then made up what it "saw". This module is the net under them: it
fixes typos and mishearings ("samera", "frpont", "kemra", Devanagari कैमरा) and looks at which words are present, not at their order.
"""

import re
from difflib import SequenceMatcher

_TOKEN = re.compile(r"[\wऀ-ॿ]+")

_ALIASES = {
    "camera": "camera", "cameras": "camera", "webcam": "camera", "cam": "camera", "kamera": "camera", "kemra": "camera", "samera": "camera",
    "camra": "camera", "kamra": "camera", "cmera": "camera", "camere": "camera", "kaimra": "camera", "kemera": "camera", "cammera": "camera",
    "कैमरा": "camera", "कैमरे": "camera", "केमरा": "camera", "कैमेरा": "camera", "कैमरा।": "camera", "कमेरा": "camera",
    "face": "face", "faces": "face", "चेहरा": "face", "चेहरे": "face", "chehra": "face", "chehre": "face",
    "see": "see", "seeing": "see", "sees": "see", "saw": "see", "dekho": "see", "dekhiye": "see", "dekh": "see", "dekhna": "see", "dikh": "see",
    "dikha": "see", "dikhao": "see", "dikhta": "see", "देखो": "see", "देखिए": "see", "देख": "see", "दिख": "see", "दिखा": "see",
    "look": "look", "looking": "look", "looks": "look",
    "watch": "watch", "watching": "watch", "nazar": "watch", "nazr": "watch", "नज़र": "watch", "नजर": "watch", "dhyan": "watch",
    "who": "who", "whos": "who", "who's": "who", "kaun": "who", "kon": "who", "कौन": "who", "person": "who", "someone": "who", "anyone": "who",
    "anybody": "who", "somebody": "who", "people": "who", "आदमी": "who", "इंसान": "who", "व्यक्ति": "who",
    "front": "front", "saamne": "front", "samne": "front", "सामने": "front", "there": "there", "here": "there",
    "remember": "remember", "recognise": "remember", "recognize": "remember", "recognition": "remember", "yaad": "remember", "याद": "remember",
    "know": "know", "pehchan": "remember", "pehchano": "remember", "पहचान": "remember", "पहचानते": "remember", "पहचानती": "remember",
    "use": "use", "using": "use", "open": "use", "check": "use", "try": "use", "activate": "use", "istemal": "use", "chalao": "use",
    "इस्तेमाल": "use", "यूज़": "use", "यूज": "use", "यूस्त": "use", "show": "use", "through": "use", "with": "use",
    "off": "off", "band": "off", "bandh": "off", "disable": "off", "बंद": "off", "on": "on", "chalu": "on", "enable": "on", "चालू": "on",
    "photo": "photo", "picture": "photo", "pic": "photo", "snap": "photo", "selfie": "photo",
    "read": "read", "padho": "read", "padh": "read", "पढ़ो": "read", "पढ़": "read",
    "door": "door", "gate": "door", "entrance": "door", "route": "door", "room": "door", "darwaza": "door", "दरवाज़ा": "door", "दरवाजा": "door",
    "seconds": "seconds", "second": "seconds", "secs": "seconds", "sec": "seconds", "minutes": "seconds", "minute": "seconds", "mins": "seconds",
    "min": "seconds", "सेकंड": "seconds", "मिनट": "seconds", "stop": "stop", "रुको": "stop", "ruko": "stop",
    "come": "come", "comes": "come", "coming": "come", "came": "come", "enter": "come", "arrive": "come", "aaye": "come", "aaya": "come",
    "आए": "come", "आया": "come",
}
_FUZZY = ("camera", "front", "person", "someone", "anyone", "anybody", "remember", "recognise", "recognize", "watching", "looking",
          "seconds", "minutes", "standing")
_FUZZY_TARGET = {"camera": "camera", "front": "front", "person": "who", "someone": "who", "anyone": "who", "anybody": "who",
                 "remember": "remember", "recognise": "remember", "recognize": "remember", "watching": "watch", "looking": "look",
                 "seconds": "seconds", "minutes": "seconds", "standing": "front"}
_COMMON = frozenset("from fronts form fort frog sense sees cameras the that this what when with have make made like love move mind".split())


def canonical_tokens(text: str) -> list[str]:
    """The message as a list of canonical words: "frpont" -> "front", "samera" -> "camera", "कैमरा" -> "camera"; other words as written."""
    tokens = []
    for raw in _TOKEN.findall(text.lower().replace("’", "'")):
        raw = raw.strip("'")
        if raw in _ALIASES:
            tokens.append(_ALIASES[raw])
            continue
        if len(raw) >= 5 and raw.isascii() and raw not in _COMMON:
            best = max(_FUZZY, key=lambda word: SequenceMatcher(None, raw, word).ratio())
            if SequenceMatcher(None, raw, best).ratio() >= 0.8:
                tokens.append(_FUZZY_TARGET[best])
                continue
        tokens.append(raw)
    return tokens


def mentions_vision(text: str) -> bool:
    """Anything about the camera, seeing, looking, faces or watching: such a message is never a web search or a chat guess."""
    tokens = set(canonical_tokens(text))
    if "camera" in tokens or "face" in tokens:
        return True
    return bool(tokens & {"see", "look", "watch"}) and bool(tokens & {"who", "front", "me", "you", "use", "come", "door", "there"})


_PEOPLE_QUESTION = re.compile(r"\bwho (?:is|are|was|were)?\s*(?:the |that |this )?(?:person |man |woman |guy |one )?(?:in |at )?(?:front|there|here|this|that|standing|with me|near)\b")


def watch_seconds(text: str) -> int | None:
    """"for 20 seconds", "for 2 minutes", "20 second tak": how long to watch, or None when no time was given."""
    lowered = text.lower()
    found = re.search(r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|सेकंड|मिनट)", lowered)
    if not found:
        return None
    value = float(found.group(1))
    unit = found.group(2)
    return max(1, round(value * (60 if unit.startswith(("min", "मिनट")) else 1)))


def loose_vision_command(text: str) -> str | None:
    """The camera request in a message that the strict phrase lists missed, or None. Words matter, not their order."""
    lowered = text.lower().replace("’", "'").replace("'", "").strip()  # "who's" -> "whos"
    tokens = canonical_tokens(lowered)
    words = set(tokens)
    camera = "camera" in words
    asks_who = "who" in words
    # watching: "watch for 20 seconds and tell me if someone comes", "watch the door", "nazar rakho"; stopping it
    if "watch" in words:
        if "stop" in words or re.search(r"\b(?:band|bandh|enough|no more)\b", lowered):
            return "watch_stop"
        if words & {"seconds", "door", "camera", "come"} or re.search(r"\b(?:for me|tell me|let me know|if (?:someone|anyone|somebody|a person|any one)|batao|bata do|rakho|rakhna|raho)\b", lowered) \
                or "nazar" in lowered or "नज़र" in lowered or "नजर" in lowered:
            return "watch_start"
    # what happened while watching: "did you see anyone?", "did anyone come?", "was there anyone?"
    if re.search(r"\bdid you (?:see|notice|spot) (?:anyone|anybody|someone|somebody|a person|any one|people|him|her|them|that)\b", lowered) \
            or re.search(r"\b(?:did|has|have) (?:anyone|anybody|someone|somebody|a person|people) (?:come|came|show|enter|pass)", lowered) \
            or re.search(r"\bwas there (?:anyone|anybody|someone|somebody|a person)\b", lowered):
        return "watch_report"
    # the faces store: "do you remember my face?"
    if "face" in words and words & {"remember", "know"}:
        if re.search(r"\b(?:do|did|can|could|are|will) you\b|\bkya\b|क्या", lowered) or lowered.endswith("?"):  # a question, not "remember my face"
            return "face_known"
    if camera:
        if words & {"off"} and not words & {"use"}:
            return None  # "camera off" is the strict list's job
        if asks_who:
            return "face_who"
        if "read" in words:
            return "vision_read"
        if "photo" in words:
            return None
        if words & {"use", "see", "look", "front", "watch", "check", "who", "there"} or len(tokens) == 1:
            return "vision_look"
        return None
    if _PEOPLE_QUESTION.search(" ".join(tokens)) or (asks_who and "front" in words) or (asks_who and "there" in words and len(tokens) <= 3):
        return "face_who"
    if tokens in (["look"], ["see"], ["look", "me"], ["see", "me"], ["look", "at", "me"], ["just", "look"], ["now", "look"]):
        return "vision_look"  # "look", "see me": a bare request to use the camera
    if re.search(r"\bwhat (?:do|can|did|are) you (?:see|seeing|looking at)\b", lowered) or re.search(r"\bwhat(?:'s| is) in front of (?:you|the camera)\b", lowered) \
            or ("front" in words and words & {"see", "look"} and "you" in words):
        return "vision_look"
    if words & {"see", "look"} and words & {"me", "you"} and re.search(r"\b(?:can|do|could|will|try|just|please|ab|kya)\b", lowered) \
            and not re.search(r"\b(?:look up|see you|see ya|look after|look for|look like|looks like)\b", lowered) and len(tokens) <= 7:
        return "vision_look" if "me" in words or "front" in words else None
    return None
