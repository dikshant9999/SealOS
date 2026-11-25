"""Dates and times in everyday speech, in English, Hinglish and Hindi: "tomorrow at 7 am", "on 12 December", "in 2 hours",
"kal subah 7 baje", "every day at 9 pm", "शाम 5 बजे". Nothing here calls a model.

``parse_when(message, now)`` finds the time words in a message, removes them, and returns what was said (``When``) together
with the text that is left. ``resolve(when, now)`` turns that into one moment, or says what is missing.
"""

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTH_ALIASES = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    "janvari": 1, "farvari": 2, "agast": 8, "sitambar": 9, "sitamber": 9, "aktubar": 10, "navambar": 11, "navamber": 11,
    "disambar": 12, "disamber": 12,
}
_WEEKDAY_ALIASES = {
    "mon": 0, "tue": 1, "tues": 1, "wed": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4, "sat": 5, "sun": 6,
    "somvar": 0, "somwar": 0, "mangalvar": 1, "mangalwar": 1, "budhvar": 2, "budhwar": 2, "guruvar": 3, "guruwar": 3, "veervar": 3,
    "brihaspativar": 3, "shukravar": 4, "shukrawar": 4, "shanivar": 5, "shaniwar": 5, "ravivar": 6, "raviwar": 6, "itvaar": 6, "itwar": 6,
}
HINDI_MONTHS = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]
HINDI_WEEKDAYS = ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"]

# Hindi words (Devanagari) written the way Hinglish writes them, so one parser handles both.
_DEVANAGARI_WORDS = {
    "कल": "kal", "आज": "aaj", "परसों": "parso", "सुबह": "subah", "दोपहर": "dopahar", "शाम": "shaam", "रात": "raat", "बजे": "baje",
    "मिनट": "minute", "घंटे": "ghante", "घंटा": "ghante", "घण्टे": "ghante", "आधे": "aadhe", "आधा": "aadha", "डेढ़": "dedh", "ढाई": "dhai",
    "साढ़े": "saade", "सवा": "sava", "पौने": "paune", "रोज़": "roz", "रोज": "roz", "रोजाना": "roz", "हर": "har", "दिन": "din",
    "में": "mein", "बाद": "baad", "हफ़्ते": "hafte", "हफ्ते": "hafte", "सप्ताह": "hafte",
    "याद दिलाना": "yaad dilana", "याद दिलाओ": "yaad dilao", "याद दिला देना": "yaad dila dena", "याद दिलाइए": "yaad dilao",
    "सोमवार": "somvar", "मंगलवार": "mangalvar", "बुधवार": "budhvar", "गुरुवार": "guruvar", "शुक्रवार": "shukravar", "शनिवार": "shanivar",
    "रविवार": "ravivar", "एक": "ek", "दो": "do", "तीन": "teen", "चार": "char", "पांच": "paanch", "पाँच": "paanch", "छह": "chhe",
    "सात": "saat", "आठ": "aath", "नौ": "nau", "दस": "das", "ग्यारह": "gyarah", "बारह": "barah",
    "छे": "chhe", "छः": "chhe", "बजकर": "baje", "बजके": "baje", "बजकर": "baje", "मिनिट": "minute", "मिनट्स": "minute",
}
# Hindi numbers 13 to 59 (Devanagari), written the way _HI_NUM spells them, for "नौ बजकर अड़तीस मिनट" = 9:38.
_DEVANAGARI_NUMBERS = dict(zip("""तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस
तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास
इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ""".split(), """terah chaudah pandrah solah satrah atharah unnis bees ikkis baais teis
chaubis pachis chhabbis sattais atthais untis tees ikatis battis tentis chautis paintis chhattis saintis adtis untalis chalis ikatalis bayalis
taintalis chauvalis paintalis chhiyalis saintalis adtalis unchas pachas ikyavan bavan trepan chauvan pachpan chhappan satavan athavan unsath""".split()))
_DEVANAGARI_NUMBERS.update({"पन्द्रह": "pandrah", "अट्ठारह": "atharah", "अड़तालिस": "adtalis", "पैंसठ": "paintha"})
_DEVANAGARI_WORDS.update(_DEVANAGARI_NUMBERS)
_HINDI_MONTH_WORDS = {name: MONTHS[index] for index, name in enumerate(HINDI_MONTHS)}
_HINDI_MONTH_WORDS.update({"फरवरी": "february", "सितम्बर": "september", "नवम्बर": "november", "दिसम्बर": "december", "अक्तूबर": "october"})
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEV = "ऀ-ॿ"


def latinise(text: str) -> str:
    """Devanagari digits, months and time words written in Latin letters; everything else is left as it was."""
    text = text.translate(_DIGITS).replace("a.m.", "am").replace("p.m.", "pm").replace("A.M.", "am").replace("P.M.", "pm")
    words = {**_DEVANAGARI_WORDS, **_HINDI_MONTH_WORDS}
    for word in sorted(words, key=len, reverse=True):
        if word in text:
            text = re.sub(rf"(?<![{_DEV}]){re.escape(word)}(?![{_DEV}])", f" {words[word]} ", text)
    return text


_HOUR_NAMES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_UNIT_NAMES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TEEN_NAMES = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS_NAMES = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_SPOKEN_CLOCK = re.compile(
    rf"\b(?P<at>at\s+)?(?P<h>{'|'.join(_HOUR_NAMES)})[\s,]+(?:(?P<oh>(?:oh|o|zero)\s+(?P<ou>{'|'.join(_UNIT_NAMES)}))"
    rf"|(?P<teen>{'|'.join(_TEEN_NAMES)})|(?P<tens>{'|'.join(_TENS_NAMES)})(?:[\s-]+(?P<tu>{'|'.join(_UNIT_NAMES)}))?)"
    r"(?:\s*(?P<ap>[ap]\.?\s?m\.?)(?![a-z]))?", re.IGNORECASE)


def spoken_clock(text: str) -> str:
    """A time said in English words, as Whisper sometimes writes it, as digits: "nine thirty eight pm" is "9:38 pm", "seven oh five a.m."
    is "7:05 am". Needs "am/pm" or "at" before it, so "five twenty items" is left alone."""
    def convert(found: re.Match) -> str:
        if not found.group("ap") and not found.group("at"):
            return found.group(0)
        minute = (_UNIT_NAMES[found.group("ou").lower()] if found.group("oh") else _TEEN_NAMES[found.group("teen").lower()] if found.group("teen")
                  else _TENS_NAMES[found.group("tens").lower()] + (_UNIT_NAMES[found.group("tu").lower()] if found.group("tu") else 0))
        if minute > 59:
            return found.group(0)
        meridiem = re.sub(r"[^ap]", "", found.group("ap").lower())[:1] + "m" if found.group("ap") else ""
        return f"{found.group('at') or ''}{_HOUR_NAMES[found.group('h').lower()]}:{minute:02d}{' ' + meridiem if meridiem else ''}"
    return _SPOKEN_CLOCK.sub(convert, text)


_SMALL = {"a": 1, "an": 1, "one": 1, "ek": 1, "two": 2, "do": 2, "three": 3, "teen": 3, "four": 4, "char": 4, "five": 5, "paanch": 5,
          "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "das": 10, "fifteen": 15, "twenty": 20, "thirty": 30,
          "half": 0.5, "aadha": 0.5, "aadhe": 0.5, "dedh": 1.5, "dhai": 2.5}
_UNIT_SECONDS = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600, "ghante": 3600, "ghanta": 3600,
                 "ghantey": 3600, "day": 86400, "din": 86400, "week": 604800, "hafte": 604800, "hafta": 604800}
_SMALL.update({"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
               "forty": 40, "fifty": 50, "sixty": 60, "chaar": 4, "panch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9,
               "bees": 20, "tees": 30, "chalis": 40, "pachas": 50, "saath": 60})
_COMPOUND = r"(?:twenty|thirty|forty|fifty)[ -](?:one|two|three|four|five|six|seven|eight|nine)"  # "forty five"
_NUMBER = r"\d+(?:\.\d+)?|half an?|an? half|" + _COMPOUND + "|" + "|".join(sorted(_SMALL, key=len, reverse=True))

# Hindi numbers written in Latin letters, 1 to 59 (for "teen baj ke teis minute" = 3:23).
_HI_NUM = {}
for _value, _words in enumerate("""ek do teen chaar|char paanch|panch chhe|chhah|che saat aath nau das gyarah barah terah chaudah pandrah solah satrah
atharah unnis|unnees bees ikkis baais|bais teis|teyis|tayis chaubis pachis chhabbis sattais atthais untis tees ikatis battis tentis chautis
paintis chhattis saintis adtis untalis chalis ikatalis bayalis taintalis chauvalis paintalis chhiyalis saintalis adtalis unchas pachas ikyavan
bavan trepan chauvan pachpan chhappan satavan athavan unsath""".split(), 1):
    for _word in _words.split("|"):
        _HI_NUM[_word] = _value
_HI_WORDS = "|".join(sorted(_HI_NUM, key=len, reverse=True))
_HI_HOURS = "|".join(word for word in sorted(_HI_NUM, key=len, reverse=True) if _HI_NUM[word] <= 12)
_UNITS = r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|ghante|ghanta|ghantey|din|hafte|hafta"
_RELATIVE = re.compile(rf"\b(?:in\s+)?(?P<n>{_NUMBER})\s*(?P<u>{_UNITS})\b\s*(?:from now|later|mein|me|baad|ke baad|bad)?", re.IGNORECASE)
_RELATIVE_NEEDS_IN = re.compile(rf"\b(?:in|after|within)\s+(?P<n>{_NUMBER})\s*(?P<u>{_UNITS})\b(?:\s+from now)?", re.IGNORECASE)
_RELATIVE_HINGLISH = re.compile(rf"\b(?P<n>{_NUMBER})\s*(?P<u>{_UNITS})\s*(?:mein|me|baad|ke baad|bad|later|from now)\b", re.IGNORECASE)
_FOLLOWING = re.compile(rf"\s*(?:and\s+)?(?P<n>{_NUMBER})\s*(?P<u>{_UNITS})\b", re.IGNORECASE)
_HALF_HOUR = re.compile(r"\b(?:in\s+)?(?:half an hour|an hour and a half|half hour)\b(?:\s+from now)?(?:\s*(?:baad|mein|me|later)\b)?", re.IGNORECASE)

_REPEAT = re.compile(
    r"\b(?:every\s+(?P<every>day|morning|evening|night|weekday|weekdays|week|"
    rf"(?:{'|'.join(WEEKDAYS)}|{'|'.join(_WEEKDAY_ALIASES)})))\b|\b(?P<daily>daily|everyday|roz|rozana|har din|har roz|hr din)\b"
    r"|\b(?P<weekdays>weekdays|on weekdays|har weekday)\b|\b(?P<weekly>weekly|har hafte|every week|har hafta)\b"
    rf"|\bhar\s+(?P<har>{'|'.join(_WEEKDAY_ALIASES)})\b", re.IGNORECASE)

_TODAY = re.compile(r"\b(?:today|aaj|tonight|this evening|this morning|this afternoon)\b", re.IGNORECASE)
_TOMORROW = re.compile(r"\b(?:tomorrow|tmrw|tmr|kal)\b", re.IGNORECASE)
_DAY_AFTER = re.compile(r"\b(?:day after tomorrow|parso|parson|parsoon)\b", re.IGNORECASE)
_MONTH_NAMES = "|".join([*MONTHS, *_MONTH_ALIASES])
_WEEKDAY_NAMES = "|".join([*WEEKDAYS, *_WEEKDAY_ALIASES])
_DAY_MONTH = re.compile(rf"\b(?:on\s+)?(?:the\s+)?(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s*(?:of\s+)?(?P<m>{_MONTH_NAMES})\b\.?(?:,?\s*(?P<y>20\d\d))?", re.IGNORECASE)
_MONTH_DAY = re.compile(rf"\b(?:on\s+)?(?P<m>{_MONTH_NAMES})\b\.?\s*(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(?P<y>20\d\d))?", re.IGNORECASE)
_NUMERIC_DATE = re.compile(r"\b(?:on\s+)?(?P<d>\d{1,2})[/-](?P<m>\d{1,2})(?:[/-](?P<y>(?:20)?\d\d))?\b")
_ISO_DATE = re.compile(r"\b(?P<y>20\d\d)-(?P<m>\d{2})-(?P<d>\d{2})\b")
_WEEKDAY = re.compile(rf"\b(?:(?P<mod>next|this|coming|on)\s+)?(?P<w>{_WEEKDAY_NAMES})\b", re.IGNORECASE)

_MERIDIEM = re.compile(r"\b(?:at\s+|by\s+|around\s+)?(?P<h>\d{1,2})(?:(?:[:.]|\s*,\s*|\s+)(?P<m>[0-5]\d))?\s*(?P<ap>am|pm)\b", re.IGNORECASE)
_DOT_CLOCK = re.compile(r"\b(?:at\s+)?(?P<h>\d{1,2})\.(?P<m>[0-5]\d)\b(?![\d%])")
_HINDI_MINUTES = re.compile(rf"\b(?P<h>\d{{1,2}}|{_HI_HOURS})\s*baj(?:e|ke|kar)?\s*(?:ke\s+|kar\s+)?(?P<m>\d{{1,2}}|{_HI_WORDS})\s*(?:minute|min|mint)s?\b", re.IGNORECASE)
_SAADE = re.compile(rf"\b(?P<pre>saade|sava|paune)\s+(?P<h>\d{{1,2}}|{_HI_HOURS})\b", re.IGNORECASE)
_CLOCK24 = re.compile(r"\b(?:at\s+|by\s+)?(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)\b")
_BAJE = re.compile(rf"\b(?P<pre>saade|sava|paune)?\s*(?P<h>\d{{1,2}}|{_HI_HOURS})\s*baje\b", re.IGNORECASE)
_DEDH = re.compile(r"\b(?P<w>dedh|dhai)\s*baje\b", re.IGNORECASE)
_AT_HOUR = re.compile(r"\b(?:at|by|around)\s+(?P<h>\d{1,2})\b(?![:\d])(?!\s*(?:st|nd|rd|th)\b)(?!\s*(?:" + _MONTH_NAMES + r")\b)", re.IGNORECASE)
_NOON = re.compile(r"\b(?:at\s+)?(?P<w>noon|midday|midnight)\b", re.IGNORECASE)
_PERIOD = re.compile(r"\b(?:in the |this )?(?P<p>morning|subah|afternoon|dopahar|evening|shaam|night|raat|tonight)\b", re.IGNORECASE)
_HOUR_WORDS = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12}


@dataclass(frozen=True)
class When:
    delta: timedelta | None = None  # "in 2 hours"
    day: date | None = None  # a date that was named (or worked out from "tomorrow", "Friday")
    clock: time | None = None  # a time of day that was named
    repeat: str | None = None  # "daily", "weekdays" or "weekly"
    weekday: int | None = None  # for "every Monday"
    period: str | None = None  # "morning", "afternoon", "evening" or "night"
    ambiguous_hour: bool = False  # "at 7" with nothing saying am or pm
    text: str = ""  # what is left of the message once the time words are removed


def _number(token: str) -> float:
    token = token.lower().strip()
    if token in {"half an", "half a", "half", "a half", "an half"}:
        return 0.5
    if re.fullmatch(_COMPOUND, token):
        return float(sum(_SMALL[part] for part in re.split(r"[ -]", token)))
    return float(token) if re.fullmatch(r"\d+(?:\.\d+)?", token) else float(_SMALL.get(token, 1))


def _cut(text: str, match: re.Match) -> str:
    return text[:match.start()] + " " + text[match.end():]


def _next_date(today: date, month: int, day: int, year: int | None) -> date | None:
    try:
        if year:
            return date(year, month, day)
        candidate = date(today.year, month, day)
        return candidate if candidate >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


def _weekday_index(word: str) -> int | None:
    word = word.lower()
    if word in WEEKDAYS:
        return WEEKDAYS.index(word)
    return _WEEKDAY_ALIASES.get(word)


def _month_index(word: str) -> int:
    word = word.lower()
    return MONTHS.index(word) + 1 if word in MONTHS else _MONTH_ALIASES[word]


def _clock_from(hour: int, minute: int = 0) -> time | None:
    return time(hour, minute) if 0 <= hour <= 23 and 0 <= minute <= 59 else None


def parse_when(message: str, now: datetime) -> When:
    """What the message says about when, and the message without those words. Nothing found: an empty When."""
    text = spoken_clock(latinise(message))
    today = now.date()
    delta = day = clock = repeat = weekday = period = None
    ambiguous = False

    if found := _REPEAT.search(text):
        text = _cut(text, found)
        every = (found.group("every") or found.group("har") or "").lower()
        if found.group("weekdays") or every in {"weekday", "weekdays"}:
            repeat = "weekdays"
        elif found.group("weekly") or every == "week":
            repeat = "weekly"
        elif every and (_weekday_index(every) is not None):
            repeat, weekday = "weekly", _weekday_index(every)
        else:
            repeat = "daily"
            if every in {"morning", "evening", "night"}:
                period = {"morning": "morning", "evening": "evening", "night": "night"}[every]

    relative = _HALF_HOUR.search(text)
    if relative:
        delta, text = timedelta(minutes=30), _cut(text, relative)
    else:
        while relative := (_RELATIVE_NEEDS_IN.search(text) or _RELATIVE_HINGLISH.search(text)):  # "1 hour and 30 minutes" adds up
            unit = re.sub(r"s$", "", relative.group("u").lower()) if relative.group("u").lower() not in {"ghante", "ghanta", "ghantey"} else "ghante"
            part = timedelta(seconds=_number(relative.group("n")) * _UNIT_SECONDS.get(unit, _UNIT_SECONDS.get(unit.rstrip("s"), 60)))
            delta = (delta or timedelta()) + part
            text = _cut(text, relative)
            while following := _FOLLOWING.match(text, relative.start()):  # ...and the parts that come straight after it
                more = re.sub(r"s$", "", following.group("u").lower()) if following.group("u").lower() not in {"ghante", "ghanta", "ghantey"} else "ghante"
                delta += timedelta(seconds=_number(following.group("n")) * _UNIT_SECONDS.get(more, _UNIT_SECONDS.get(more.rstrip("s"), 60)))
                text = text[:following.start()] + " " + text[following.end():]

    if delta is None:
        if found := _DAY_AFTER.search(text):
            day, text = today + timedelta(days=2), _cut(text, found)
        elif found := _TOMORROW.search(text):
            day, text = today + timedelta(days=1), _cut(text, found)
        elif found := _TODAY.search(text):
            day, text = today, _cut(text, found)
            if re.search(r"tonight|evening", found.group(0), re.IGNORECASE):
                period = period or ("night" if "tonight" in found.group(0).lower() else "evening")
            elif "morning" in found.group(0).lower():
                period = period or "morning"
            elif "afternoon" in found.group(0).lower():
                period = period or "afternoon"
        if day is None:
            for pattern in (_ISO_DATE, _DAY_MONTH, _MONTH_DAY, _NUMERIC_DATE):
                found = pattern.search(text)
                if not found:
                    continue
                groups = found.groupdict()
                month = int(groups["m"]) if groups["m"].isdigit() else _month_index(groups["m"])
                year = int(groups["y"]) if groups.get("y") else None
                if year is not None and year < 100:
                    year += 2000
                parsed = _next_date(today, month, int(groups["d"]), year)
                if parsed is not None:
                    day, text = parsed, _cut(text, found)
                    break
        if day is None and repeat != "weekly":
            found = _WEEKDAY.search(text)
            if found and (found.group("mod") or len(found.group("w")) > 3):  # "sat", "sun", "wed" alone are ordinary words
                index = _weekday_index(found.group("w"))
                ahead = (index - today.weekday()) % 7 or 7
                day, text = today + timedelta(days=ahead), _cut(text, found)

        if found := (_MERIDIEM.search(text)):
            hour, minute, ap = int(found.group("h")), int(found.group("m") or 0), found.group("ap").lower()
            if 1 <= hour <= 12:
                clock = _clock_from(hour % 12 + (12 if ap == "pm" else 0), minute)
                text = _cut(text, found)
        elif found := _DEDH.search(text):
            clock = _clock_from(1 if found.group("w").lower() == "dedh" else 2, 30)
            ambiguous = True
            text = _cut(text, found)
        elif found := _HINDI_MINUTES.search(text):
            hour = int(found.group("h")) if found.group("h").isdigit() else _HI_NUM[found.group("h").lower()]
            minute = int(found.group("m")) if found.group("m").isdigit() else _HI_NUM[found.group("m").lower()]
            clock = _clock_from(hour % 24, minute) if minute < 60 else None
            ambiguous = clock is not None and hour <= 12
            text = _cut(text, found)
        elif found := _CLOCK24.search(text):
            clock = _clock_from(int(found.group("h")), int(found.group("m")))
            ambiguous = 1 <= int(found.group("h")) <= 12 and not found.group("h").startswith("0")
            text = _cut(text, found)
        elif found := (_BAJE.search(text) or _SAADE.search(text)):
            raw = found.group("h").lower()
            hour = int(raw) if raw.isdigit() else _HI_NUM[raw]
            pre = (found.group("pre") or "").lower()
            minute = {"saade": 30, "sava": 15, "paune": 45}.get(pre, 0)
            if pre == "paune":
                hour = (hour - 1) or 12
            clock = _clock_from(hour % 24, minute) if hour <= 12 else _clock_from(hour, minute)
            ambiguous = hour <= 12
            text = _cut(text, found)
        elif found := _DOT_CLOCK.search(text):
            clock = _clock_from(int(found.group("h")), int(found.group("m")))
            ambiguous = 1 <= int(found.group("h")) <= 12 and not found.group("h").startswith("0")
            text = _cut(text, found)
        elif found := _NOON.search(text):
            clock = time(12, 0) if found.group("w").lower() != "midnight" else time(0, 0)
            text = _cut(text, found)
        elif found := _AT_HOUR.search(text):
            hour = int(found.group("h"))
            if 0 <= hour <= 23:
                clock = _clock_from(hour)
                ambiguous = 1 <= hour <= 12
                text = _cut(text, found)
        period_match = _PERIOD.search(text)
        if period_match:
            word = period_match.group("p").lower()
            period = period or {"morning": "morning", "subah": "morning", "afternoon": "afternoon", "dopahar": "afternoon",
                                "evening": "evening", "shaam": "evening", "night": "night", "raat": "night", "tonight": "night"}[word]
            text = _cut(text, period_match)
            if word == "tonight" and day is None:
                day = today
    return When(delta, day, clock, repeat, weekday, period, ambiguous and clock is not None, re.sub(r"\s+", " ", text).strip())


def _hour_options(when: When, kind: str, today_only: bool) -> list[time]:
    """The times of day a named hour can mean, most likely first. An hour with nothing to say am or pm is both: for today the
    next one that is still ahead counts, for another day the usual reading ("at 5" is 5 pm, "at 8" is 8 am)."""
    clock = when.clock
    if clock is None or not when.ambiguous_hour:
        return [clock] if clock else []
    hour, minute = clock.hour % 12, clock.minute  # 0..11; 0 is twelve
    if when.period == "morning":
        return [_clock_from(hour, minute)]
    if when.period == "afternoon":
        return [_clock_from(12 if hour == 0 else hour + 12, minute)]
    if when.period in {"evening", "night"}:
        return [_clock_from(hour + 12 if hour else (0 if when.period == "night" else 12), minute)]
    if kind == "alarm":
        return [_clock_from(hour, minute)]
    if hour == 0:
        return [_clock_from(12, minute)]
    am, pm = _clock_from(hour, minute), _clock_from(hour + 12, minute)
    if today_only:
        return [am, pm]  # whichever is next
    return [am if hour >= 7 else pm]


def _soonest(day: date, options: list[time], now: datetime) -> datetime:
    moments = [datetime.combine(day, option, now.tzinfo) for option in options if option]
    ahead = [moment for moment in moments if moment > now]
    return min(ahead) if ahead else moments[-1]


def resolve(when: When, now: datetime, kind: str = "reminder") -> tuple[datetime | None, str | None]:
    """(the moment, None) or (None, what is missing): "time" when only a date was given, "when" when nothing was."""
    if when.delta is not None:
        return now + when.delta, None
    day = when.day
    options = _hour_options(when, kind, today_only=(day is None or day == now.date()) and not when.repeat)
    if not options:
        return None, ("time" if (day is not None or when.repeat) else "when")
    if when.repeat:
        return _next_repeat(_soonest(day or now.date(), options, now), now, when), None
    if day is not None:
        return _soonest(day, options, now), None
    moment = _soonest(now.date(), options, now)
    if moment <= now:
        moment = _soonest(now.date() + timedelta(days=1), options, now)
    return moment, None

def _next_repeat(base: datetime, now: datetime, when: When) -> datetime:
    """The first moment at or after now that fits a repeating schedule, starting from ``base``."""
    candidate = base
    if when.repeat == "weekly" and when.weekday is not None:
        candidate += timedelta(days=(when.weekday - candidate.weekday()) % 7)
    for _ in range(400):
        fits = candidate > now and (when.repeat != "weekdays" or candidate.weekday() < 5)
        if fits:
            return candidate
        candidate += timedelta(days=7 if when.repeat == "weekly" else 1)
    return candidate


def with_time(when: When, clock: time) -> When:
    """The same When with a time of day filled in (the answer to "what time?")."""
    return replace(when, clock=clock, ambiguous_hour=False)


def advance(due: datetime, repeat: str | None, now: datetime) -> datetime | None:
    """The next moment after ``now`` for a repeating reminder that was due at ``due``; None if it does not repeat."""
    if not repeat:
        return None
    step = timedelta(days=7 if repeat == "weekly" else 1)
    candidate = due + step
    for _ in range(800):
        if candidate > now and (repeat != "weekdays" or candidate.weekday() < 5):
            return candidate
        candidate += step
    return candidate


# ---------------------------------------------------------------- saying a moment
def clock_text(value: time | datetime) -> str:
    hour = value.hour % 12 or 12
    return f"{hour}:{value.minute:02d} {'AM' if value.hour < 12 else 'PM'}"


def describe(due: datetime, now: datetime, style: str | None = None) -> str:
    """The exact date and time: "Saturday, 12 December 2026 at 9:00 AM" (Hindi months and days in Devanagari)."""
    if style == "devanagari":
        return f"{HINDI_WEEKDAYS[due.weekday()]}, {due.day} {HINDI_MONTHS[due.month - 1]} {due.year}, {clock_text(due)}"
    return f"{WEEKDAYS[due.weekday()].title()}, {due.day} {MONTHS[due.month - 1].title()} {due.year} at {clock_text(due)}"


def parse_clock_setting(value: str) -> int | None:
    """"8:00", "8", "08:30" or "7 am" as minutes after midnight; None when it is not a time."""
    text = value.strip().lower()
    found = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", text)
    if not found:
        return None
    hour, minute, ap = int(found.group(1)), int(found.group(2) or 0), found.group(3)
    if ap:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ap == "pm" else 0)
    return hour * 60 + minute if hour < 24 and minute < 60 else None


def describe_day(day: date, style: str | None = None) -> str:
    """"Saturday, 12 December" (Hindi in Devanagari)."""
    if style == "devanagari":
        return f"{HINDI_WEEKDAYS[day.weekday()]}, {day.day} {HINDI_MONTHS[day.month - 1]}"
    return f"{WEEKDAYS[day.weekday()].title()}, {day.day} {MONTHS[day.month - 1].title()}"


def repeat_label(repeat: str, due: datetime, style: str | None = None) -> str:
    if style == "devanagari":
        return {"daily": "रोज़", "weekdays": "हर कार्यदिवस"}.get(repeat, f"हर {HINDI_WEEKDAYS[due.weekday()]}")
    if style == "hinglish":
        return {"daily": "roz", "weekdays": "har weekday"}.get(repeat, f"har {WEEKDAYS[due.weekday()].title()}")
    return {"daily": "every day", "weekdays": "every weekday"}.get(repeat, f"every {WEEKDAYS[due.weekday()].title()}")
