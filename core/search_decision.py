"""Deciding whether a question needs a web search.

A small model's idea of what it knows is not reliable (it described Infinity War when asked about Avengers: Doomsday), so
for factual questions about the outside world Seal asks the model, in one short call without thinking, whether it can
be sure of the answer: ``SEARCH: <query>`` or ``NO``. When that call fails or answers something else, the caller falls
back to the regex in core/router.py. A second net catches replies that sound unsure (``sounds_unsure``).
"""

import logging
import re

from core.assistant_requests import site_of
from core.router import asks_about_user, detect_intent, search_topic
from core.garble import looks_garbled
from core.text_match import stem
from core.vision_words import mentions_vision

logger = logging.getLogger(__name__)

MAX_DECISION_TOKENS = 40

DECISION_PROMPT = """You decide whether answering the user's message needs a web search. Reply with exactly one line and nothing else:
SEARCH: <a clean search query: only the words the user said (fix an obvious speech-recognition slip in a name), 2 to 6 words. Never add words they did not say, such as "release date", "plot" or "review". Add the year only when they ask about the latest or newest of something.>
or
NO

Today's date is {today}.

Choose SEARCH for: films, TV shows, games, music, books, people, companies, products, sports results and fixtures, news, prices,
releases, awards, elections, who holds an office or a job now (president, prime minister, CEO, captain), anything from 2024 or
later, anything you do not clearly recognise, and any name you are not sure about. Choose SEARCH for requests that ask for facts about these ("tell me about X", "who is X", "when does X come out").
Choose NO for stable knowledge: the distance to the Moon, capitals, definitions, history before 2024, science, maths ideas,
how-to questions, advice, translations, opinions, jokes, greetings, small talk, and anything about the user themselves.
When in doubt, choose SEARCH.
The previous exchange, if there is one, is shown so you can resolve follow-ups such as "tell me more" or "when does it
come out": write the query with the real names from it.

Examples:
Tell me about Avengers Doomsday. -> SEARCH: Avengers Doomsday
Who won the latest IPL? -> SEARCH: IPL winner {year}
Who is the prime minister of the UK? -> SEARCH: UK prime minister now
What is the distance between Earth and Moon? -> NO
Tell me about black holes. -> NO
Why is the sky blue? -> NO
How are you today? -> NO
What does my sister like? -> NO"""

_SEARCH = re.compile(r"^\W*SEARCH\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_NO = re.compile(r"^\W*NO\b\W*$", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

# Small talk and replies that never need the web (the model would say NO; this saves the call).
_SMALL_TALK = re.compile(
    r"^\W*(?:hi|hello|hey|hii+|yo|thanks?|thank you|ok(?:ay)?|cool|nice|great|good (?:morning|afternoon|evening|night)|bye|goodbye|"
    r"how are you|how(?:'s| is) it going|what'?s up|namaste|namaskar|shukriya|dhanyavaad|theek hai|accha|haan|nahi|yes|no|"
    r"(?:aap|tum) kaise (?:ho|hain|hai)|kaise ho|आप कैसे (?:हो|हैं)|तुम कैसे हो|कैसे हो|नमस्ते|धन्यवाद|शुक्रिया|ठीक है|अच्छा)"
    r"(?:\W+(?:seal|there|buddy|friend|yaar))?\W*$", re.IGNORECASE)
_OPINION = re.compile(r"\b(?:do you (?:like|think|prefer|feel|believe)|what do you think|your (?:opinion|favou?rite)|would you rather|"
                      r"how do you feel|are you (?:happy|sad|real|human|an ai|alive|ok))\b", re.IGNORECASE)
# Questions about Seal itself ("how was your day", "kya haal hai", "आपका नाम क्या है"): chat, never a web search. Skipping the
# decision here matters in Hindi, where the decision call swaps the main model in and the language model back out.
_ABOUT_SEAL = re.compile(
    r"^\W*(?:(?:and|so|hey|ok(?:ay)?|seal)\W+)*(?:what|who|how|where|when|why)\b[^?]*?"
    r"(?:\byour\b|\bare you\b|\bwere you\b|\bhave you been\b|\b(?:made|created|built|named) you\b"
    r"|\bdo you (?:do|live|work|sleep|eat|feel|mean)\b)"
    r"|\bkya (?:haal|hal)\b|^\W*(?:aur )?(?:kaisa|kya) chal raha\b|\bsab (?:theek|thik|badhiya)\b"
    r"|\b(?:aap|tum)(?:ka|ki|ke|hara|hari|hare)\b|\b(?:aap|tum) (?:kaise|kaisi|kaun|kahan|kahaan|kya kar)\b"
    r"|क्या हाल|^\W*(?:और )?(?:कैसा|क्या) चल रहा|सब ठीक|(?:आपक|तुम्हार)[ाीे]|(?:आप|तुम) (?:कैसे|कैसी|कौन|कहाँ|कहां|क्या कर)",
    re.IGNORECASE)
_STATEMENT_ABOUT_SELF = re.compile(r"^\W*(?:i am|i'm|im|i have|i've|my|i feel|i like|i love|i hate|main|mera|meri|mujhe|मैं|मेरा|मेरी)\b",
                                   re.IGNORECASE)

UNCERTAIN = re.compile(
    r"\b(?:i'?m not (?:certain|sure|positive)|i am not (?:certain|sure)|not (?:certain|sure) (?:about|if|whether|what|that)|"
    r"i (?:believe|think|guess|suppose|assume|recall|vaguely)|i(?:'| a)m (?:unsure|not aware|not familiar)|i (?:don'?t|do not) "
    r"(?:know|have (?:any )?(?:information|details|data))|i could be (?:wrong|mistaken)|if i (?:remember|recall) (?:correctly|right)|"
    r"as far as i know|to my knowledge|rumou?red?|reportedly|allegedly|supposedly|may or may not|"
    r"as of my (?:last|knowledge|training)|my (?:training|knowledge) (?:data|cutoff|cut-off)|unconfirmed|"
    r"(?:may|might|could) have changed|not (?:aware|familiar) (?:of|with)|can'?t (?:say|confirm|be sure)|cannot (?:say|confirm))\b"
    r"|मुझे (?:पक्का )?नहीं (?:पता|मालूम)|शायद|मुझे लगता है|मुझे यक़ीन नहीं|पक्का नहीं|\bshayad\b|\bpakka nahi\b|\bmujhe nahi pata\b",
    re.IGNORECASE)


def sounds_unsure(reply: str) -> bool:
    """The reply hedges ("I'm not certain", "I believe", "rumored") or admits it does not know."""
    return bool(UNCERTAIN.search(reply))


# A game move, said aloud ("pawn e5", often heard as "Bon E5"; "knight f3", "e2 to e4", "castle kingside"): never a web search.
_PIECE = r"(?:pawn|pond|pon|pun|bon|born|bone|bonn|knight|night|nite|bishop|rook|rock|queen|king)"
_CHESS_MOVE = re.compile(
    rf"^\W*(?:{_PIECE}\s+)?(?:(?:to|takes|captures|x)\s+)?[a-h]\s?[1-8](?:\s*(?:to|takes|captures|x|-)\s*[a-h]\s?[1-8])?"
    rf"(?:\s+(?:check|mate|checkmate))?\W*$"
    rf"|^\W*(?:{_PIECE}\s+)?[a-h]\s?[1-8]\s+(?:to|takes|captures)\s+[a-h]\s?[1-8]\W*$"
    rf"|^\W*(?:castle|castles|castling)(?:\s+(?:kingside|queenside|king side|queen side|short|long))?\W*$"
    rf"|^\W*(?:o-o(?:-o)?|0-0(?:-0)?)\W*$", re.IGNORECASE)
_QUESTION_OR_COMMAND = re.compile(
    r"^\W*(?:who|what|when|where|why|how|which|whose|is|are|was|were|do|does|did|can|could|will|would|should|tell|show|give|explain|"
    r"search|find|look|define|describe|list|name|play|open|set|start|stop|remind|translate|calculate|"
    r"kya|kaun|kab|kahan|kaise|kyun|kitna|kitne|batao|bataiye|dikhao|samjhao|क्या|कौन|कब|कहाँ|कहां|कैसे|क्यों|कितना|बताओ|बताइए)\b"
    r"|\?", re.IGNORECASE)


def is_game_move(message: str) -> bool:
    """A chess-style move such as "pawn e5" or "e2 to e4" (real chess play, with a board, is for a later phase)."""
    return bool(_CHESS_MOVE.match(message.strip()))


def is_unclear_fragment(message: str) -> bool:
    """A single word that is neither a question, a command nor small talk ("Bon", "pawn"): most likely a mis-heard phrase, so
    Seal asks what was meant instead of searching or guessing. (Two words can be a title: "Avengers Doomsday".)"""
    text = message.strip()
    words = re.findall(r"[^\W_]+", text)
    if len(words) != 1 or _QUESTION_OR_COMMAND.match(text) or _SMALL_TALK.match(text) or _OPINION.search(text):
        return False
    if asks_about_user(text) or _STATEMENT_ABOUT_SELF.match(text) or _ABOUT_SEAL.search(text):
        return False
    return detect_intent(text) == "llm"


def is_chat(message: str) -> bool:
    """Small talk, an opinion, a remark about the user or a question about Seal: there are no "details" to offer after it."""
    text = message.strip()
    return bool(_SMALL_TALK.match(text) or _OPINION.search(text) or _STATEMENT_ABOUT_SELF.match(text) or _ABOUT_SEAL.search(text)
                or asks_about_user(text))


def worth_deciding(message: str) -> bool:
    """A message that could be a factual question or request about the outside world. Small talk, opinions, statements
    about the user and questions about the user's own details or about Seal itself are skipped (maths, timers, memory commands and the like
    never get here: the router answers them first)."""
    text = message.strip()
    if not any(char.isalnum() for char in text) or _SMALL_TALK.match(text) or _OPINION.search(text):
        return False
    if mentions_vision(text) or looks_garbled(text):
        return False  # the camera, seeing, looking and faces are never a web search; neither is noise
    if is_game_move(text) or is_unclear_fragment(text):
        return False  # a game move, or a single word: nothing to look up
    if asks_about_user(text) or _STATEMENT_ABOUT_SELF.match(text) or _ABOUT_SEAL.search(text):
        return False
    return detect_intent(text) == "llm"


_LATEST = re.compile(r"\b(?:latest|newest|current|recent|new|last|upcoming)\b", re.IGNORECASE)


def faithful_query(query: str, message: str) -> str:
    """The search query without words the user didn't say. The model likes to add "release date" or "plot"; only a year may be
    added, and only for a "latest" question. A named website becomes site:domain. Nothing left: the message's own topic."""
    if site_of(message):
        return search_topic(message) or query
    said = {stem(word.lower()) for word in re.findall(r"[^\W_]+", message)}
    latest = bool(_LATEST.search(message))
    kept = []
    for token in query.split():
        bare = re.sub(r"^\W+|\W+$", "", token)
        if bare and (stem(bare.lower()) in said or (latest and re.fullmatch(r"20\d\d", bare))):
            kept.append(token)
    return " ".join(kept) if kept else (search_topic(message) or message.strip())


def parse_decision(raw: str) -> str | None | bool:
    """``SEARCH: query`` -> the query; ``NO`` -> None; anything else -> False (no usable decision)."""
    text = _THINK.sub("", raw or "").strip()
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if _NO.match(line):
        return None
    found = _SEARCH.match(line)
    if found:
        query = found.group(1).strip().strip("\"'`").strip()
        query = re.sub(r"\s+", " ", query)[:200]
        return query if re.search(r"\w", query) else False
    return False


FORCE_NOTE = ("\n\nThe answer so far sounded unsure, so a search is certain to be needed: reply with SEARCH: and the best "
              "query. Do not reply NO.")


def decide(generator, message: str, today: str, context: str = "", force: bool = False) -> str | None | bool:
    """Ask the model. ``generator(messages)`` returns its text. Returns the search query, None for "no search needed",
    or False when the call failed or the answer was not one of the two forms (the caller then uses its fallback).
    ``context`` is the previous exchange; ``force`` demands a query (used when a reply sounded unsure)."""
    year = (re.search(r"\b(20\d\d)\b", today) or re.match(r"(.*)", "2026")).group(1)
    system = DECISION_PROMPT.format(today=today, year=year) + (FORCE_NOTE if force else "")
    user = f"{context}\n\nMessage: {message}" if context else message
    prompt = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return parse_decision(generator(prompt))
    except Exception as error:  # any failure of this optional step means "use the fallback", never a failed answer
        logger.warning("Search decision failed (%s); using the rule-based fallback.", type(error).__name__)
        return False
