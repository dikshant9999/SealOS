"""Wake phrases ("hey seal", "I'm home, Seal"): recognised from what a small Whisper model hears.

Ordinary wake-word detectors need a trained model per phrase. Seal instead transcribes each short burst of
speech with a tiny Whisper model and looks for any of the configured phrases, so new phrases (in English or
Hindi) need no training. Audio is never stored.
"""

import random
import re

# Whisper often hears the name "Seal" as a similar word.
_SOUNDS_LIKE_SEAL = {"seal", "seel", "sil", "siel", "ceil", "seale", "seals", "zeal", "sealy", "cecil", "steal", "sele", "sill",
                     "सील", "सिल", "सील।"}
_HOME_WORDS = {"home"}
_REPLACE = [(re.compile(r"\bi am\b"), "im"), (re.compile(r"\bi'm\b"), "im"), (re.compile(r"\bdaddy's\b|\bdaddys\b"), "daddy"),
            (re.compile(r"\bdad's\b|\bdads\b"), "daddy"), (re.compile(r"\bwake-up\b"), "wake up")]
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?|[" + chr(0x0900) + "-" + chr(0x097F) + "]+")


def _words(text: str) -> list[str]:
    text = text.lower()
    for pattern, replacement in _REPLACE:
        text = pattern.sub(replacement, text)
    words = [word.replace("'", "") for word in _WORD.findall(text)]
    return ["seal" if word in _SOUNDS_LIKE_SEAL else word for word in words]


def match_wake_phrase(text: str, phrases) -> tuple[str, str] | None:
    """(the phrase heard, what was said after it) if the text contains a wake phrase, else None."""
    words = _words(text)
    for phrase in phrases:
        target = _words(phrase)
        for start in range(len(words) - len(target) + 1):
            if words[start:start + len(target)] == target:
                # What follows the phrase is the request, e.g. "hey seal, what's the time" -> "what's the time".
                tail = words[start + len(target):]
                rest = " ".join(tail)
                return phrase, rest
    return None


_HOME_GREETINGS = {
    "morning": ["Good morning, sir. Welcome home.", "Welcome back, sir. Bit early for adventures, isn't it?"],
    "afternoon": ["Welcome home, sir. Good afternoon.", "Good to have you back, sir."],
    "evening": ["Good evening, sir. Welcome home.", "Welcome back, sir. How was the day?"],
    "night": ["Welcome home, sir. It's rather late.", "Ah, you're back, sir. Late night again?"],
}
_ATTENTION = ["Yes, sir?", "At your service, sir.", "I'm listening, sir.", "Sir?", "Go ahead, sir."]


def greeting_for(phrase: str, hour: int, choose=random.choice) -> str:
    """What Seal says when woken: a welcome for the "home" phrases, otherwise a short "Yes, sir?"."""
    if _HOME_WORDS & set(_words(phrase)):
        part = "morning" if 5 <= hour < 12 else "afternoon" if hour < 17 else "evening" if hour < 22 else "night"
        if hour < 5:
            part = "night"
        return choose(_HOME_GREETINGS[part])
    return choose(_ATTENTION)
