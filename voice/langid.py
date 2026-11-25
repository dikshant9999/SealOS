"""Choosing between English and Hindi for a speech clip, and telling English that Whisper wrote in Devanagari.

Whisper detects the language of every clip on its own. For a short clip ("Today, 9:40 pm") or one with Indian names ("Bhopal,
Madhya Pradesh") the guess is often Hindi, and in Hindi mode it writes the English sounds in Devanagari ("तुधे नाएं फोर्टी प्यम").
The functions here are pure (no model, no audio), so every rule is tested:

* ``restrict`` keeps only the languages the user speaks (``voice_languages``) and renormalises their probabilities.
* ``hindi_is_clear`` says whether Hindi clearly won; if not, the clip is also transcribed as English.
* ``transliterated_english`` spots Devanagari that is really English words.
* ``pick`` chooses the better of two transcripts by Whisper's own confidence and by whether the words are real.
"""

import re
from dataclasses import dataclass

from core.garble import COMMON_HINDI

DEFAULT_LANGUAGES = ("en", "hi")
HINDI_CLEAR = 0.7  # Hindi must have at least this share (among the allowed languages) to be trusted without a second opinion
HINT_BOOST = 2.0  # Seal just asked a question in English: English counts double before the shares are worked out
REAL_WORDS_LOW = 0.6  # below this share of real-looking English words, an English transcript is penalised
PENALTY = 1.0  # taken off a transcript's average log-probability for each problem found

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORD = re.compile(r"[ऀ-ॿ]+|[A-Za-z]+(?:'[A-Za-z]+)?")

# English words as Whisper hears them in Hindi mode: a Devanagari spelling of numbers, "p.m.", time and place words. Whole words.
TRANSLITERATED_ENGLISH = frozenset("""
फोर्टी फिफ्टी थर्टी तर्टी ट्वेंटी ट्वेन्टी सिक्स्टी सेवं सेवन सेवेन नाएं नाइन नाईन नाइन्टी एट एट्टी ट्वेल्व ट्वेल्भ
फाइव फाईव फोर थ्री टू वन सिक्स एट नाइन टेन इलेवन पीएम एएम प्यम प्म अम ऍम पी॰एम॰ तुधे टुडे टुमारो टुमॉरो टूमारो
नियर बाय अबाउट टेल मी रिमाइंड रिमाइण्ड रिमांइड रिमाइन्ड रेमाइंड रिमाइंडर कॉल मॉम वाटर ड्रिंक
टाइम व्हाट वॉट व्हेन व्हेयर हाउ व्हाई वेदर ओके प्लीज़ प्लीज थैंक्स थैंक थैंक्यू हैलो हेलो हाय सेट अलार्म रिमाइंडर
मॉर्निंग इवनिंग नाइट आफ्टरनून नून मिडनाइट मिनट्स ऑवर ऑवर्स आवर आवर्स मिनिट डे वीक मंथ
""".split())

# A small list of very common English words. A word that is not here still counts as real if it is shaped like English
# (vowels, no run of consonants), so names and rarer words are not punished; gibberish is.
COMMON_ENGLISH = frozenset("""
a about after again all also am an and any are as at be because been before but by call can could day did do does drink for from get
give go has have he her here hey him his how i if in is it its just know let like me more my near no not now of off ok okay on one
or our out please remind reminder say see set she so some tell than thank thanks that the their them then there these they this time
to today tomorrow tonight up us want was we what when where which who why will with would yes yet you your about morning evening night
afternoon noon midnight water weather minutes minute hour hours pm am o'clock seal play stop start open close show read look find
tell me about new what's whats it's i'm
""".split())
_ONE_VOWEL_OR_Y = re.compile(r"[aeiouy]", re.IGNORECASE)
_CONSONANT_RUN = re.compile(r"[^aeiouy\W\d_]{5,}", re.IGNORECASE)


def parse_languages(value) -> tuple[str, ...]:
    """"en,hi" (or a list) as ("en", "hi"). Raises ValueError for anything that is not two or three letter codes."""
    items = value if isinstance(value, (list, tuple)) else str(value or "").replace(";", ",").split(",")
    codes = []
    for item in items:
        code = str(item).strip().lower()
        if not code:
            continue
        if not re.fullmatch(r"[a-z]{2,3}", code):
            raise ValueError(f"'{item}' is not a language code such as 'en' or 'hi'.")
        if code not in codes:
            codes.append(code)
    return tuple(codes) or DEFAULT_LANGUAGES


def restrict(probabilities, languages=DEFAULT_LANGUAGES, hint: str | None = None) -> dict[str, float]:
    """Language shares among the allowed ones only (they add up to 1). ``probabilities`` is Whisper's list of (language, probability)
    or a dict. Urdu, Marathi and the rest are dropped, never chosen. A ``hint`` language counts ``HINT_BOOST`` times."""
    pairs = dict(probabilities) if probabilities else {}
    weights = {code: max(0.0, float(pairs.get(code, 0.0))) * (HINT_BOOST if code == hint else 1.0) for code in languages}
    total = sum(weights.values())
    if total <= 0:
        # Whisper put nearly everything on languages we do not allow (Urdu for Hindi, for example): Hindi-speakers get Hindi.
        weights = {code: 1.0 for code in languages}
        if "ur" in pairs and "hi" in weights:
            weights["hi"] = 2.0
        total = sum(weights.values())
    return {code: weight / total for code, weight in weights.items()}


def best_language(shares: dict[str, float]) -> str:
    return max(shares, key=shares.get)


def hindi_is_clear(shares: dict[str, float]) -> bool:
    """Hindi won by a clear margin (so a Hindi clip is trusted as it is)."""
    return best_language(shares) == "hi" and shares.get("hi", 0.0) >= HINDI_CLEAR


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def devanagari_share(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    return sum(bool(_DEVANAGARI.match(char)) for char in letters) / len(letters) if letters else 0.0


def transliterated_english(text: str) -> bool:
    """Devanagari text that is really English: it contains Devanagari spellings of English words (फोर्टी, प्यम, नियर) or, for a longer
    string, hardly any ordinary Hindi words. Real Hindi ("कल सुबह सात बजे याद दिलाना") is never called that."""
    if devanagari_share(text) < 0.5:
        return False
    tokens = [word for word in words(text) if _DEVANAGARI.search(word)]
    if not tokens:
        return False
    english = sum(token in TRANSLITERATED_ENGLISH for token in tokens)
    hindi = sum(token in COMMON_HINDI for token in tokens)
    if english and english >= hindi:
        return True
    if len(tokens) >= 3 and hindi / len(tokens) < 0.15:
        return True  # several words and almost none is a common Hindi word: it is sounds, not Hindi
    return False


def real_word_share(text: str) -> float:
    """Share of the Latin words that look like real English: a common word, or shaped like one (a vowel, no long consonant run)."""
    latin = [word.lower() for word in words(text) if not _DEVANAGARI.search(word)]
    if not latin:
        return 0.0
    good = sum(word in COMMON_ENGLISH or (len(word) >= 2 and bool(_ONE_VOWEL_OR_Y.search(word)) and not _CONSONANT_RUN.search(word))
               for word in latin)
    return good / len(latin)


@dataclass(frozen=True)
class Candidate:
    text: str
    language: str
    logprob: float | None  # Whisper's average log-probability (None: unknown)


def score(candidate: Candidate) -> float:
    """Higher is better: the average log-probability, less a penalty for English written as Devanagari or English that is not words."""
    base = candidate.logprob if candidate.logprob is not None else -1.0
    if not candidate.text.strip():
        return -10.0
    if transliterated_english(candidate.text):
        base -= PENALTY * 2
    elif candidate.language == "en" and real_word_share(candidate.text) < REAL_WORDS_LOW:
        base -= PENALTY
    return base


def pick(first: Candidate, second: Candidate | None) -> Candidate:
    """The better of two transcripts of the same clip (the first wins a tie)."""
    if second is None:
        return first
    return second if score(second) > score(first) else first


HINDI_CLOSE = 0.3  # English won, but Hindi has at least this share: Hinglish may be hiding, so Hindi is tried too


def second_language(shares: dict[str, float], text: str) -> str | None:
    """The other language to try on this clip, or None. Hindi won but not clearly (or its text is English in disguise): try
    English. English won but Hindi is close: try Hindi, so Hinglish still works."""
    top = best_language(shares)
    if top == "hi":
        return "en" if (not hindi_is_clear(shares) or transliterated_english(text)) and "en" in shares else None
    if top == "en" and shares.get("hi", 0.0) >= HINDI_CLOSE:
        return "hi"
    return None
