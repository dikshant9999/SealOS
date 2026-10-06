"""Search old conversations: "what did I say about pizza last week?" (4.6).

Messages are matched by topic words in the saved history and its monthly archive. Messages saved since
timestamps were added carry the time they were sent ("at"), so a period such as "last week" can be applied;
older messages have no date and are only used when nothing dated matches.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from core.text_match import STOP_WORDS, keywords, overlap

MAX_RESULTS = 6
MAX_EXCERPT_CHARS = 400

_REQUEST = re.compile(
    r"\bwhat (?:did|have|was) (?:i|we) (?:say|said|tell|told|mention|mentioned|write|wrote|talk|talked|discuss|discussed|saying|talking|ask|asked|asking)"
    r"(?: you| to you)?(?: anything)? (?:about|regarding|on)\b"
    r"|\b(?:did|have) (?:i|we) (?:ever )?(?:say|said|tell|told|mention|mentioned|talk|talked|speak|spoken|chat|chatted|discuss|discussed|ask|asked)"
    r"(?: you| to you)?(?: anything)? (?:about|regarding)\b"
    r"|\bwhen did (?:i|we) (?:last |first )?(?:say|said|tell|told|mention|mentioned|talk|talked|speak|chat|discuss|ask|asked)(?: you| to you)?(?: anything)? (?:about|regarding)?\b"
    r"|\b(?:search|look through|look in|check|go through) (?:our|my|the|your) (?:old |past |previous )?"
    r"(?:chats?|conversations?|chat history|history|messages)\b"
    r"|\bfind (?:where|when) (?:i|we) (?:said|mentioned|talked about|told you about)\b"
    r"|\b(?:remember|recall) (?:the time )?when (?:i|we) (?:ask|asked|say|said|tell|told|mention|mentioned|talk|talked)\b"
    r"|\bwhen (?:i|we) (?:last |first )?(?:asked|said|told|mentioned|talked)(?: you| to you)?(?: anything)? (?:about|regarding)\b"
    r"|\bwhat (?:date|day|time)\b.*\b(?:i|we) (?:ask|asked|say|said|tell|told|mention|mentioned|talk|talked)\b.*\babout\b"
    r"|\bmaine .*\b(?:ke|ki) (?:baare|bare) (?:mein|me|main) (?:kya|kab) (?:kaha|bola|bataya|likha|pucha|poocha|puchha)\b"
    r"|\b(?:humne|hamne|maine) .*\b(?:ke|ki) (?:baare|bare) (?:mein|me|main) (?:kab|kya) baat\b"
    r"|\bpurani (?:baat(?:on|ein)?|chats?) (?:mein|me) (?:dhoondo|dhundo|dekho)\b"
    r"|मैंने .*(?:के|की) बारे में (?:क्या|कब) (?:कहा|बोला|बताया|लिखा|पूछा)|(?:हमने|मैंने) .*(?:के|की) बारे में (?:कब|क्या) बात"
)
# Words of the request itself, removed to leave the topic.
_REQUEST_WORDS = re.compile(
    r"\b(?:search|look through|look in|check|go through|find|where|when|what|did|have|ever|last|i|we|say|said|tell|told|mention"
    r"|mentioned|write|wrote|talk|talked|discuss|discussed|speak|spoken|chat|chatted|saying|talking|ask|asked|asking|first|so|then|remember|recall|time|you|to|anything|about|regarding|this|that"
    r"|our|my|the|your|old|past|previous|chats?|conversations?|history|messages|for|maine|humne|hamne|ke|ki|baare|bare|mein|me|main"
    r"|kya|kab|kaha|bola|bataya|likha|pucha|poocha|puchha|baat|purani|baaton|baatein|dhoondo|dhundo|dekho|tha|thi|hai)\b"
)

_HINDI_REQUEST_WORDS = frozenset("के की बारे में मैंने हमने क्या कब कहा बोला बताया लिखा पूछा बात था थी है".split())

# Periods, with what each covers (see period_range).
_PERIODS = [
    ("today", re.compile(r"\btoday\b|\baaj\b|(?<!\S)आज(?!\S)")),
    ("yesterday", re.compile(r"\byesterday\b|\bkal\b|(?<!\S)कल(?!\S)")),
    ("this_week", re.compile(r"\bthis week\b|\bis hafte\b|इस हफ़्ते|इस हफ्ते")),
    ("last_week", re.compile(r"\blast week\b|\bpichle hafte\b|पिछले हफ़्ते|पिछले हफ्ते")),
    ("this_month", re.compile(r"\bthis month\b|\bis mahine\b|इस महीने")),
    ("last_month", re.compile(r"\blast month\b|\bpichle mahine\b|पिछले महीने")),
]
_LAST_DAYS = re.compile(r"\b(?:last|past|previous) (\d{1,3}) days\b|\bpichle (\d{1,3}) din\b|पिछले (\d{1,3}) दिन")
_PERIOD_NAMES = {"today": "today", "yesterday": "yesterday", "this_week": "this week", "last_week": "last week",
                 "this_month": "this month", "last_month": "last month"}


def is_chat_search(text: str) -> bool:
    return bool(_REQUEST.search(text.lower()))


def parse_request(text: str) -> tuple[str, str | None]:
    """(topic, period) of a search request; period is a key such as "last_week" or "days:3", or None."""
    lowered = text.lower()
    period = None
    if match := _LAST_DAYS.search(lowered):
        period = f"days:{next(group for group in match.groups() if group)}"
        lowered = lowered[:match.start()] + " " + lowered[match.end():]
    else:
        for name, pattern in _PERIODS:
            if match := pattern.search(lowered):
                period = name
                lowered = lowered[:match.start()] + " " + lowered[match.end():]
                break
    # "... tell me on what date I asked you about pizza": the topic is what comes after the last "about".
    if (about := list(re.finditer(r"\babout\b", lowered))) and lowered[about[-1].end():].strip():
        lowered = lowered[about[-1].end():]
    topic = _REQUEST_WORDS.sub(" ", lowered)
    topic = re.sub(r"[^\w\s'" + chr(0x0900) + "-" + chr(0x097F) + "-]", " ", topic)
    return " ".join(word for word in topic.split() if word not in _HINDI_REQUEST_WORDS and word not in STOP_WORDS), period


def period_range(period: str | None, now: datetime) -> tuple[datetime | None, datetime | None]:
    """The start and end of a period in the user's local time. "last week" means from the start of last week
    until now, so a chat a few days ago is found whichever way the user meant it."""
    if period is None:
        return None, None
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period.startswith("days:"):
        return today - timedelta(days=int(period[5:])), now
    if period == "today":
        return today, now
    if period == "yesterday":
        return today - timedelta(days=1), today
    week_start = today - timedelta(days=today.weekday())
    if period == "this_week":
        return week_start, now
    if period == "last_week":
        return week_start - timedelta(days=7), now
    month_start = today.replace(day=1)
    if period == "this_month":
        return month_start, now
    previous_month_start = (month_start - timedelta(days=1)).replace(day=1)
    return previous_month_start, now  # last_month


def describe_period(period: str | None) -> str | None:
    if period is None:
        return None
    if period.startswith("days:"):
        return f"the last {period[5:]} days"
    return _PERIOD_NAMES.get(period)


@dataclass(frozen=True)
class Match:
    said_at: datetime | None
    role: str
    text: str
    reply: str | None  # Seal's answer to a matching user message


def _time(entry: dict, timezone) -> datetime | None:
    try:
        moment = datetime.fromisoformat(entry["at"])
    except (KeyError, TypeError, ValueError):
        return None
    return moment.astimezone(timezone) if moment.tzinfo else None


def search(entries: list[dict], topic: str, start: datetime | None, end: datetime | None, timezone) -> list[Match]:
    """The best matching messages, oldest first. Undated messages count only when no dated message matches."""
    words = keywords(topic)
    if not words:
        return []
    found, skip_reply = [], False
    for position, entry in enumerate(entries):
        role, text = entry.get("role"), entry.get("content", "")
        if role == "user" and is_chat_search(text):
            skip_reply = True  # an earlier search for the same thing is not what the user is looking for
            continue
        if skip_reply and role == "assistant":
            skip_reply = False
            continue
        skip_reply = False
        score = overlap(words, text)
        if not score or role not in {"user", "assistant"}:
            continue
        reply = None
        if role == "user" and position + 1 < len(entries) and entries[position + 1].get("role") == "assistant":
            reply = entries[position + 1].get("content")
        # What the user said counts more than Seal's own replies.
        found.append((score * (2 if role == "user" else 1), position, Match(_time(entry, timezone), role, text, reply)))
    if start is None:
        pool = found
    else:
        pool = [item for item in found if item[2].said_at is not None and start <= item[2].said_at <= end] \
            or [item for item in found if item[2].said_at is None]
    best = sorted(pool, key=lambda item: (-item[0], -item[1]))[:MAX_RESULTS]
    # A user message and Seal's reply to it are one excerpt.
    shown, results = set(), []
    for _score, position, match in sorted(best, key=lambda item: item[1]):
        if match.role == "assistant" and position - 1 in shown:
            continue
        shown.add(position)
        results.append(match)
    return results


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_EXCERPT_CHARS else text[:MAX_EXCERPT_CHARS].rsplit(" ", 1)[0] + " ..."


_TODAY = {None: "today at {time}", "hinglish": "aaj {time} baje", "devanagari": "आज {time} बजे"}
_YESTERDAY = {None: "yesterday at {time}", "hinglish": "kal {time} baje", "devanagari": "कल {time} बजे"}
_ON_DATE = {None: "{weekday} {day} {month} {year} at {time}", "hinglish": "{weekday} {day} {month} {year}, {time} baje",
            "devanagari": "{weekday} {day} {month} {year}, {time} बजे"}


def describe_when(moment: datetime, now: datetime | None = None, style: str | None = None) -> str:
    """When a message was sent, as people say it: "today at 14:41", "yesterday at 09:10" or "Friday 2 October 2026 at 12:00"."""
    time = moment.strftime("%H:%M")
    if now is not None:
        days = (now.date() - moment.date()).days
        if days == 0:
            return _TODAY.get(style, _TODAY[None]).format(time=time)
        if days == 1:
            return _YESTERDAY.get(style, _YESTERDAY[None]).format(time=time)
    return _ON_DATE.get(style, _ON_DATE[None]).format(weekday=moment.strftime("%A"), day=moment.day, month=moment.strftime("%B"),
                                                      year=moment.year, time=time)


def format_excerpts(matches: list[Match], now: datetime | None = None) -> str:
    lines = []
    for match in matches:
        when = describe_when(match.said_at, now) if match.said_at else "date not recorded"
        if match.role == "user":
            lines.append(f"[{when}] The user said: {_short(match.text)}")
            if match.reply:
                lines.append(f"  You (Seal) replied: {_short(match.reply)}")
        else:
            lines.append(f"[{when}] You (Seal) said: {_short(match.text)}")
    return "\n".join(lines)


_RELATIVE_DAY_WORDS = {0: ("today", "aaj", "आज"), 1: ("yesterday", "kal", "कल")}
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december")
_DAY_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?(?: of)? (" + "|".join(_MONTHS) + r")\b"
                        r"|\b(" + "|".join(_MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?\b")


def _dates_in(text: str) -> set[tuple[int, int]]:
    """(day, month) pairs written in a reply, such as "12th October" or "October 12"."""
    found = set()
    for match in _DAY_MONTH.finditer(text):
        day, month = (match.group(1), match.group(2)) if match.group(1) else (match.group(4), match.group(3))
        found.add((int(day), _MONTHS.index(month) + 1))
    return found


def says_when(reply: str, matches: list[Match], now: datetime) -> bool:
    """True when the reply says when one of the dated matches was said (a time, day or date) and names no other date."""
    text = reply.lower()
    dated = [match.said_at for match in matches if match.said_at is not None]
    if _dates_in(text) - {(moment.day, moment.month) for moment in dated}:
        return False  # it names a date that none of the found messages has: a made-up date
    for moment in dated:
        clues = [moment.strftime("%H:%M"), f"{moment.hour % 12 or 12}:{moment.minute:02d}", moment.strftime("%A").lower()]
        clues += _RELATIVE_DAY_WORDS.get((now.date() - moment.date()).days, ())
        if (moment.day, moment.month) in _dates_in(text) or \
                any(re.search(r"(?<!\w)" + re.escape(clue) + r"(?!\w)", text) for clue in clues):
            return True
    return False


def when_summary(matches: list[Match], now: datetime, style: str | None = None) -> str | None:
    """The times of the dated matches, newest first, for a note under the answer; None if none is dated."""
    moments = sorted({match.said_at for match in matches if match.said_at is not None}, reverse=True)[:3]
    return ", ".join(describe_when(moment, now, style) for moment in moments) or None
