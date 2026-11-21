"""Small request shapes the router recognises: copying, "call me <name>", things Seal can't do yet, and "the time in <place>"."""

import re

_PREFIX = r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:(?:please|can you|could you|will you|would you|now|just|ok|okay)[, ]+)*"

# ---------------------------------------------------------------- copy
_COPY_WORDS = frozenset("it this that the text note reply answer message result all of everything for me please to clipboard on "
                        "karo kar do paste your last thing you said read here".split())


def is_copy_request(message: str) -> bool:
    """"Copy it", "copy this", "copy the text for me": put the last thing Seal read or said on the clipboard."""
    text = message.lower().strip().rstrip(".!? ")
    found = re.match(_PREFIX + r"copy\b(?P<rest>.*)$", text)
    if not found:
        return False
    rest = re.findall(r"[a-z]+", found.group("rest"))
    return len(rest) <= 8 and all(word in _COPY_WORDS for word in rest)


# ---------------------------------------------------------------- "call me sir"
_NOT_A_NAME = frozenset("back later tomorrow tonight today now soon when if maybe at on in after before again anytime whenever "
                        "tomorrow morning evening tonight home up out the a an my me it this that you him her them please".split())
_CALL_ME = re.compile(
    _PREFIX + r"(?:from now on[, ]+)?(?:call|address|refer to|greet) me (?:as )?(?P<name>[^\W\d_][\w'.-]*(?: [^\W\d_][\w'.-]*){0,2})"
    r"(?: from now on| always| henceforth| please| ok| okay)*[\s.!?]*$")
_CALL_ME_HINDI = re.compile(
    r"^(?:mujhe|mujhko|muje|mereko)\s+(?P<name>[^\W\d_][\w'.-]*(?: [^\W\d_][\w'.-]*){0,2})\s+(?:bulao|bolo|kaho|kehna|bulana|bola karo|bulaya karo)"
    r"[\s.!?]*$")


def call_me_name(message: str) -> str | None:
    """The name the user wants to be called ("call me sir" -> "sir"), or None. "Call me back" or "call me at 5" are not names."""
    text = message.strip()
    found = _CALL_ME.match(text.lower()) or _CALL_ME_HINDI.match(text.lower())
    if not found:
        return None
    start = found.start("name")
    name = text[start:start + len(found.group("name"))].strip(" .,!?'-")
    words = name.lower().split()
    if not words or words[0] in _NOT_A_NAME or any(word in {"at", "on", "when", "if", "back", "later"} for word in words):
        return None
    return name


# ---------------------------------------------------------------- phoning and messaging: planned, not built
_PHONE = re.compile(
    _PREFIX + r"(?:(?:make|place|give|do) (?:a |an )?(?:phone |voice |video )?(?:call|ring)\b|(?:call|phone|ring|dial|video call)\s+"
    r"(?!me\b|it\b|this\b|that\b|yourself\b|you\b|these\b|those\b|the (?:name|thing)\b)[\w+]|phone (?:call|number))")
_WHATSAPP = re.compile(r"\bwhats ?app\b|\bwhatsapp\b")
_MESSAGING = re.compile(
    _PREFIX + r"(?:send|write|text|message|msg|dm|sms)\b.*\b(?:whats ?app|sms|text message|a message to|an sms|a text to|message to)\b"
    r"|\b(?:whats ?app|sms) (?:message |msg )?(?:to|karo|bhejo|bhej do)\b|\bsend (?:a |an )?(?:message|text|sms|whatsapp) to\b"
    r"|\b(?:message|text|whatsapp) (?:karo|bhejo|bhej do)\b")


def unsupported_action(message: str) -> str | None:
    """"phone_call" or "messaging" for requests Seal can't do until the automation phase, else None."""
    text = message.lower().strip()
    if re.match(_PREFIX + r"whats ?app\s+(?!is\b|web\b|status\b|the\b|a\b)\w", text):
        return "messaging"
    if _WHATSAPP.search(text) and re.search(r"\b(?:send|write|text|message|msg|dm|bhej\w*|karo|open|reply)\b", text):
        return "messaging"
    if _MESSAGING.search(text):
        return "messaging"
    if call_me_name(message) is None and _PHONE.search(text):
        return "phone_call"
    return None


# ---------------------------------------------------------------- the time somewhere
_PLACE = re.compile(r"\btime (?:is it |it is )?(?:right now |now |currently )?in\s+(?P<place>[^?.!]+?)\s*(?:right now|now|currently|today)?[?.! ]*$")

_ZONE_PLACES = {
    "asia/kolkata": "india indian kolkata calcutta delhi new delhi mumbai bombay bangalore bengaluru chennai hyderabad pune ist",
    "asia/calcutta": "india indian kolkata calcutta delhi new delhi mumbai bombay bangalore bengaluru chennai hyderabad pune ist",
}
_NAME_PLACES = {"india standard time": _ZONE_PLACES["asia/kolkata"], "ist": _ZONE_PLACES["asia/kolkata"]}


def asked_place(message: str) -> str | None:
    found = _PLACE.search(message.lower().strip())
    return found.group("place").strip() if found else None


def is_local_place(place: str, timezone_key: str | None, timezone_name: str | None, saved_places: tuple[str, ...] = ()) -> bool:
    """Whether the place asked about is where the user is: the clock's own zone (India for IST...) or a place they saved."""
    wanted = re.sub(r"^(?:the )?", "", place.lower().strip())
    local = set()
    if timezone_key and timezone_key.lower() in _ZONE_PLACES:
        local |= set(_ZONE_PLACES[timezone_key.lower()].split(" ")) | {"new delhi"}
    if timezone_name and timezone_name.lower() in _NAME_PLACES:
        local |= set(_NAME_PLACES[timezone_name.lower()].split(" ")) | {"new delhi"}
    if timezone_key and "/" in timezone_key:
        local.add(timezone_key.split("/", 1)[1].replace("_", " ").lower())
    local |= {place_name.lower() for place_name in saved_places}
    return wanted in local or any(wanted == name for name in local)


# ---------------------------------------------------------------- a named website: search that site
_DOT = re.compile(r"\s+dot\s+(?=(?:com|in|org|net|io|co|ai|app|dev|info|edu|gov)\b)", re.IGNORECASE)
_DOMAIN = re.compile(r"(?<![\w@.-])(?:https?://)?(?:www\.)?(?P<domain>[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:com|in|org|net|io|co|ai|app|dev|info|edu|gov|us|uk|tech|xyz)(?:\.[a-z]{2})?)\b(?:/\S*)?",
                     re.IGNORECASE)
_GENERIC = re.compile(r"\b(?:everything|anything|all|stuff|things?|the web|web|website|site|webpage|page|pages|of|from|on|in|at|about|"
                      r"information|info|details?|the|this|that|for|me|please|tell|show|find|search|look|up|what|is|are|its|it'?s|"
                      r"and|to|give|get|more|regarding|related)\b", re.IGNORECASE)


def site_of(text: str) -> str | None:
    """The website named in the text ("izonejobs.com", "www.izonejobs.com/jobs", "i zone jobs dot com"), lower-case, or None."""
    found = _DOMAIN.search(_DOT.sub(".", text.replace("i zone", "izone")))
    return found.group("domain").lower() if found else None


def site_query(text: str, topic: str = "") -> str | None:
    """"site:izonejobs.com" plus the rest of the topic, for a message that names a website; None when it names none."""
    domain = site_of(text)
    if domain is None:
        return None
    rest = _DOMAIN.sub(" ", _DOT.sub(".", (topic or text).replace("i zone", "izone")))
    rest = re.sub(r"\s+", " ", _GENERIC.sub(" ", rest)).strip(" ,.:;!?-")
    return f"site:{domain} {rest}".strip()


def names_only_a_site(text: str) -> bool:
    """The message names a website and nothing else to look for ("search everything from izonejobs.com")."""
    query = site_query(text, text)
    return query is not None and query == f"site:{site_of(text)}"
