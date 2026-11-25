"""Seal must not say it sees, watches or has done something unless a tool did it this turn.

A chat model asked "what do you see?" invents a room, "I'm watching" is said about a feature that does not exist, and "I've turned
on the camera" about a camera that stayed off. Real looks, watches and actions are done by tools whose replies come from
core/phrases.py, so a *chat model* reply that claims one is never true: those sentences are removed (or replaced by the honest line).
"""

import re

_SEE = r"(?:see|seeing|sees|looking at|watching|noticing|spotting|observing)"
_VISION_CLAIM = re.compile(
    rf"\bI(?:'m| am)\s+{_SEE}\b|\bI\s+(?:can\s+|do\s+|could\s+)?see\b(?!\s+(?:what|why|how|that|your point|you mean|it differently|things differently))"
    r"|\bI\s+(?:just\s+)?(?:saw|noticed|spotted)\b|\bI(?:'m| am)\s+(?:keeping an eye|on the lookout|on watch|looking(?!\s+(?:forward|into|for|up|after|at that)))\b"
    r"|\bI(?:'ll| will)\s+(?:now\s+)?(?:turn on|switch on|open|use|start|activate|enable)\s+(?:the\s+|my\s+)?(?:camera|webcam|vision)\b"
    r"|\b(?:turning|switching)\s+on\s+(?:the\s+|my\s+)?(?:camera|webcam)\b|\bI(?:'ve| have)\s+(?:turned|switched)\s+on\s+(?:the\s+|my\s+)?(?:camera|webcam)\b"
    r"|\bmy\s+camera\s+(?:is|just\s+(?:turned|switched))\s+on\b|\bI\s+(?:didn't|did not|haven't|have not)\s+(?:see|seen|notice|spot)\b"
    r"|\bI\s+(?:don't|do not)\s+see\s+(?:anyone|anybody|anything|a person|any one)\b|\bno one (?:came|came in|came by|has come)\b"
    r"|\b(?:you(?:'re| are)|there(?:'s| is| are))\s+(?:holding|wearing|sitting|standing|a blank screen)\b", re.IGNORECASE)
_ACTION_CLAIM = re.compile(
    r"\bI(?:'ve| have)\s+(?:just\s+)?(?:sent|emailed|texted|messaged|called|phoned|set|turned on|turned off|switched on|switched off|opened|started|"
    r"booked|ordered|scheduled|posted|shared|paid|deleted|installed)\b|\bI(?:'m| am)\s+(?:now\s+)?(?:sending|calling|texting|messaging|monitoring|tracking|recording|"
    r"turning on|turning off|switching on|switching off)\b", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?।])\s+")

SIGHT_LINE = 'I can\'t see anything unless you ask me to look. Say "what do you see" and I\'ll use the camera.'
ACTION_LINE = "I haven't actually done that."


def claims(reply: str) -> str | None:
    """"sight" when the reply claims to see or watch, "action" when it claims to have done something, else None."""
    if _VISION_CLAIM.search(reply):
        return "sight"
    if _ACTION_CLAIM.search(reply):
        return "action"
    return None


def clean(reply: str, sight_line: str = SIGHT_LINE, action_line: str = ACTION_LINE) -> str:
    """The reply without sentences that claim a look, a watch or an action that no tool did. If nothing real is left, the honest line."""
    kept, removed = [], set()
    for sentence in _SENTENCES.split(reply.strip()):
        kind = claims(sentence)
        if kind:
            removed.add(kind)
        else:
            kept.append(sentence)
    if not removed:
        return reply
    text = " ".join(kept).strip()
    if len(text.split()) < 6:  # what is left is not an answer: say plainly what is true
        text = (text + " " if text else "") + (sight_line if "sight" in removed else action_line)
    return text.strip()


# Messages where a chat model is likely to claim something: output is held and checked before it is shown.
_RISK = re.compile(r"\b(?:see|saw|look|looking|watch|watching|camera|webcam|face|send|sent|turn on|turn off|switch on|switch off|call|text|email|"
                   r"monitor|track|record|open|notice|anyone|someone)\b", re.IGNORECASE)


def claim_risk(message: str) -> bool:
    return bool(_RISK.search(message))
