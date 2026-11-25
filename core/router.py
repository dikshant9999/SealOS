"""Route deterministic operations that must not be fabricated by an LLM."""

import re

from core.assistant_requests import call_me_name, is_copy_request, site_query, unsupported_action
from core.chat_search import is_chat_search
from core.number_words import words_to_digits
from core.reminders import reminder_command
from core.vision_words import loose_vision_command

# Web search is used only when the user explicitly asks for it, so personal messages stay local.
_SEARCH_COMMAND = re.compile(
    r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:please |can you |could you |would you |will you )?"
    r"(?:search(?: the web| online| the internet)?(?: for)?|look up|google|find online|browse for)\b[\s,:]*",
)
# "search ..." / "look up ..." anywhere in the message ("I'm trying you to search on web about X"), but not "search engine" or "searching".
_SEARCH_VERB = re.compile(r"(?<!\bthe )(?<!\ba )(?<!\bmy )(?<!\bour )(?<!\bthis )(?<!\bthat )(?<!\bno )"
                          r"\b(?:search|look ?up|google|browse)\b(?!\s+(?:engine|bar|results?|history|box)\b)")
_NOT_A_WEB_SEARCH = re.compile(r"\b(?:chats?|conversations?|history|memory|memories)\b")
# Words after the search verb that are not the topic: "on web", "the internet", "online", "for", "about", "up".
_CONNECTOR = (r"(?:on|in|over|through|using|with|via|at|the web|the internet|the net|web|google|internet|net|online|for|about|up|me|us|it|this|that|"
              r"please|pls|plz|now|then|too|also|again|just|and|to|regarding|information|info|details?)")
# Chatter that is not part of what to search for.
_CHATTER = r"(?:buddy|dude|bro|bruh|mate|pal|yaar|bhai|seal|okay|ok|hey|kindly)"
_EXPLICIT_WEB_REQUEST = re.compile(
    r"\b(?:search the web|search online|search the internet|on the internet|online search|look (?:it|this|that) up online)\b"
    r"|\b(?:latest|recent|today'?s|breaking) (?:news|headlines)\b|\bnews (?:about|on|for|from)\b|\bwhat'?s in the news\b"
    r"|\b(?:what'?s|what is|how'?s|how is) the weather\b|\bweather (?:in|for|at|today|tomorrow|forecast|this week)\b|\bweather forecast\b"
    r"|\b(?:current|latest|today'?s) (?:price|stock price|share price|exchange rate) of\b|\bstock price of\b"
    # "latest updates on X", "any news about X", "what's new with X": answers that go stale, so they are searched, not guessed.
    r"|\b(?:latest|newest|recent|breaking|any) (?:updates?|news|developments?|releases?|trailers?|announcements?)\b"
    r"|\bupdates? (?:on|about|regarding)\b|\bwhat(?:'s| is) new (?:with|about|in|on)\b"
)


def is_search_request(text: str) -> bool:
    """The message asks to search or look something up ("search on web", "look up X", "I'm trying you to search about X")."""
    text = text.lower()
    return bool(_SEARCH_VERB.search(text)) and not _NOT_A_WEB_SEARCH.search(text)


def _tidy_query(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ,.:;!?-")
    return text if re.search(r"\w", text) else ""


def search_topic(message: str) -> str:
    """What the user asked to search for, without the search command and chatter; "" if they named no topic.

    "search on web buddy" -> "", "I'm trying you to search on web about Avengers doomsday" -> "Avengers doomsday";
    "tell me the latest news on SpaceX" has no command, so the whole question is the query.
    """
    text = message.strip()
    found = _SEARCH_VERB.search(text.lower()) if is_search_request(text) else None
    after = text[found.end():] if found else text
    if found:
        after = re.sub(rf"^(?:[\s,:;.!?-]+|\b{_CONNECTOR}\b)+", "", after, flags=re.IGNORECASE)
        after = re.sub(rf"(?:^|[\s,])\b{_CONNECTOR}\b[\s,.!?]*$", "", after, flags=re.IGNORECASE)
    topic = _tidy_query(re.sub(rf"\b{_CHATTER}\b[,.!?]*", " ", after, flags=re.IGNORECASE))
    # A named website is searched as that site ("site:izonejobs.com python jobs"), not as loose words.
    return site_query(message, topic or message) or topic


# Memories are saved only when the user explicitly asks, e.g. "remember that my favourite game is chess".
_REMEMBER_COMMAND = re.compile(
    r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:please |can you |could you )?(?:remember|note|save)(?: that| this)?\b(?! when\b| me\b)"
)


# Hindi / Hinglish "remember this" ("yaad rakhna ki ...", "... yeh yaad rakho", "याद रखना"), anywhere in the message.
_REMEMBER_HINDI = re.compile(r"\byaad rakh(?:o|na|iye|ein|en|oge|na ki)?\b|याद रख")


# Looking at, explaining and deleting saved memories (Memory 2.0). Checked before "remember ..." requests.
_MEMORY_LIST = re.compile(
    r"\bwhat (?:do|did|else do) you (?:remember|know|have saved|have stored) about me\b|\bwhat have you (?:saved|stored|remembered)\b"
    r"|\b(?:show|list|tell)(?: me)? (?:all )?(?:of )?(?:my |your )?(?:memories|saved facts|saved memories)\b"
    r"|\bwhat(?:'s| is) in your memory\b"
    r"|\bmere baare (?:mein|me|main) (?:tum(?:he|hein)?|aap(?:ko)?)? ?(?:kya|kya kya) (?:yaad|pata) ha(?:i|in|e)\b|\b(?:tumhe|tumhein|tumko|aapko|tujhe) kya (?:kya )?yaad ha(?:i|in|e)\b"
    r"|मेरे बारे में (?:तुम्हें |आपको )?क्या (?:क्या )?(?:याद|पता) हैं?|(?:तुम्हें|आपको) क्या (?:क्या )?याद हैं?"
)
_MEMORY_EXPLAIN = re.compile(
    r"\b(?:how|why) do you (?:know|remember|think) (?:that|this|it|my|about me|i |i'm|what|where|when|who)"
    r"|\bwhere did you (?:learn|get|hear|find) (?:that|this|it|my|about)\b|\bwhy did you (?:save|remember)\b"
    r"|\b(?:tumhe|tumhein|aapko|tujhe) (?:ye |yeh |ye baat )?kaise pata\b|(?:तुम्हें|आपको) (?:ये |यह )?कैसे पता"
)
_MEMORY_FORGET = re.compile(
    r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:please |can you |could you |now )?forget\b"
    r"|\b(?:delete|erase|remove|clear)\b.*\b(?:memory|memories|from your memory|what you remember)\b"
    r"|\bbhool ja(?:o|na|iye|ao)?\b|\bbhul ja(?:o|na|iye)?\b|भूल जा"
)
_FORGET_EVERYTHING = re.compile(
    r"\b(?:everything|all (?:of )?(?:my |your |the )?(?:memories|memory|data)|all about me|(?:whole|entire) memory)\b"
    r"|\b(?:clear|wipe|erase|delete) (?:all of |all )?your memory\s*[.!]*$"
    r"|\bsab (?:kuch|kuchh)\b|सब कुछ"
)


# Corrections replace what was saved: "actually my age is 18", "no, my favourite game is football", "change my city to Delhi".
_MEMORY_CORRECT = re.compile(
    r"^(?:(?:actually|no|nope|nah|wrong|correction|sorry)[,.!]*\s+)+(?:my|i am|i'm|i live|mera|meri|mere|main)\b"
    r"|^(?:please )?(?:change|update|correct|fix) my \w+(?: \w+)? (?:to|is)\b"
    r"|^(?:nahi|galat)[,.!]*\s+(?:mera|meri|mere|main)\b"
    r"|^(?:नहीं|गलत|ग़लत)[,.!।]*\s+(?:मेरा|मेरी|मेरे|मैं)"
)
# Going through the things Seal noticed and wants to ask about.
_MEMORY_REVIEW = re.compile(
    r"\bwhat (?:did|have) you (?:notice|noticed)\b|\b(?:review|show|check)(?: me)?(?: your| the| my)? (?:suggestions|suggested memories|noticed things)\b"
    r"|\bwhat do you want to (?:save|remember)\b|\bkya notice kiya\b|\bkya (?:save|yaad) karna hai\b"
    r"|क्या नोटिस किया|क्या (?:सेव|याद) करना है"
)

# "Did you save it?": answered from the memory files, so Seal never claims a save that didn't happen.
_MEMORY_SAVED_CHECK = re.compile(
    r"^(?:so |and |ok(?:ay)?,? )?(?:did|have|had) you (?:save|saved|remember|remembered|store|stored|note|noted)"
    r"(?: (?:it|that|this|them|those))?(?: (?:down|in (?:your )?memory))?\W*$"
    r"|^(?:(?:kya )?(?:tumne |aapne )?(?:save|yaad) (?:kiya|kar liya|rakha|rakh liya)(?: kya)?)\W*$"
    r"|^(?:क्या )?(?:तुमने |आपने )?(?:सेव|याद) (?:किया|कर लिया|रखा|रख लिया)(?: क्या)?[?।!\s]*$"
)
# Lessons Seal learned from the user's corrections of its answers.
_LESSONS_LIST = re.compile(
    r"\bwhat (?:have|did) you learn(?:ed|t)?\b(?! about me)|\b(?:did|have) you (?:learn|learned|learnt) (?:anything|something)\b|\b(?:show|list|tell)(?: me)?(?: all)?(?: of)?(?: your| my| the)? lessons\b"
    r"|\bwhat lessons\b|\bkya (?:kya )?seekha\b|\bsabak (?:dikhao|batao)\b|क्या (?:क्या )?सीखा|सबक (?:दिखाओ|बताओ)"
)
_LESSON_FORGET = re.compile(
    r"\b(?:forget|delete|remove|erase)\b.*\blessons?\b|\blessons?\b.*\b(?:forget|delete|remove|erase)\b"
    r"|\bsabak\b.*\bbh(?:oo|u)l ja|सबक.*भूल जा"
)


def memory_command(text: str) -> str | None:
    """The memory request a message makes ('memory_list', 'memory_explain', 'memory_forget', 'memory_forget_all',
    'memory_correct', 'memory_review', 'memory_saved_check', 'lessons_list', 'lesson_forget'), or None."""
    text = text.lower().strip()
    if _MEMORY_SAVED_CHECK.search(text):
        return "memory_saved_check"
    if _MEMORY_REVIEW.search(text):
        return "memory_review"
    if _LESSON_FORGET.search(text):
        return "lesson_forget"
    if _LESSONS_LIST.search(text):
        return "lessons_list"
    if _MEMORY_CORRECT.search(text) and not text.endswith("?"):
        return "memory_correct"
    if _MEMORY_FORGET.search(text):
        return "memory_forget_all" if _FORGET_EVERYTHING.search(text) else "memory_forget"
    if _MEMORY_LIST.search(text):
        return "memory_list"
    if _MEMORY_EXPLAIN.search(text):
        return "memory_explain"
    return None


def is_remember_request(text: str) -> bool:
    text = text.lower().strip()
    return bool(_REMEMBER_COMMAND.match(text) or _REMEMBER_HINDI.search(text))


def is_explicit_web_request(text: str) -> bool:
    text = text.lower().strip()
    return bool(_SEARCH_COMMAND.match(text) or is_search_request(text) or _EXPLICIT_WEB_REQUEST.search(text))


def extract_search_query(message: str) -> str:
    """The words to send to the search engine: the topic without the search command or chatter ("" if there is none)."""
    return search_topic(message)


# "Say, bottle of water" / "say hello": the user wants those words said back, not a story about them.
_SAY = re.compile(r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:(?:please|just|now|can you|could you|will you)[, ]+)*say[,:]?\s+(.+?)[\s.!?]*$")
_SAY_NOT_REPEAT = re.compile(
    r"^(?:something|anything|it|that|this|what|how|why|when|who|where|which|some|more|again|nothing|goodbye|bye|a joke|a word)\b"
    r"|\b(?:in (?:hindi|english|french|spanish|german|hinglish|urdu)|to (?:me|him|her|them|us)|about|for me|something|that|when|if|because)\b"
)


def say_request(message: str) -> str | None:
    """The words to repeat for a short, plain "say X", or None."""
    text = message.strip()
    match = _SAY.match(text.lower())
    if not match:
        return None
    words = match.group(1).strip(" ,\"'")
    if not words or len(words.split()) > 6 or _SAY_NOT_REPEAT.search(words):
        return None
    start = text.lower().find(words)
    return (text[start:start + len(words)] if start >= 0 else words).strip()


# ---------------------------------------------------------------- everyday maths phrasing
_NUM = r"-?\d+(?:\.\d+)?"
_ARITHMETIC = re.compile(r"[0-9.\+\-\*\/\(\)\%\s]+")
_MATH_PREFIX = re.compile(
    r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:please |can you |could you |tell me )?"
    r"(?:what(?:'s| is)|whats|calculate|compute|work out|how much is|evaluate)\s+"
)
_WORD_OPERATORS = [
    (r"\bmultiplied by\b|\btimes\b|(?<=\d)\s*x\s*(?=-?\d)|×", "*"),
    (r"\bdivided by\b|\bover\b|÷", "/"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"\bto the power of\b", "**"),
]
_VERB_FORMS = [
    (re.compile(rf"(?:add|sum of|the sum of) ({_NUM}) (?:and|to|plus) ({_NUM})"), "{0} + {1}"),
    (re.compile(rf"subtract ({_NUM}) from ({_NUM})"), "{1} - {0}"),
    (re.compile(rf"multiply ({_NUM}) (?:by|and|with) ({_NUM})"), "{0} * {1}"),
    (re.compile(rf"divide ({_NUM}) by ({_NUM})"), "{0} / {1}"),
    (re.compile(rf"({_NUM}) ?(?:%|percent) of ({_NUM})"), "{0} / 100 * {1}"),
    (re.compile(rf"(?:the )?square of ({_NUM})|({_NUM}) squared"), "({0}) ** 2"),
    (re.compile(rf"({_NUM}) cubed"), "({0}) ** 3"),
]


def math_expression(message: str) -> str | None:
    """Turn everyday arithmetic phrasing ("what's 5 plus 3", "15% of 80") into an expression, or None."""
    text = message.lower().strip().rstrip("?.! ")
    text = words_to_digits(text)  # "a million plus one" -> "1000000 plus 1"
    text = _MATH_PREFIX.sub("", text, count=1).replace(",", "").strip()
    for pattern, template in _VERB_FORMS:
        match = pattern.fullmatch(text)
        if match:
            values = [group for group in match.groups() if group is not None]
            return template.format(*values)
    for pattern, operator in _WORD_OPERATORS:
        text = re.sub(pattern, f" {operator} ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text and _ARITHMETIC.fullmatch(text) and re.search(r"\d", text) and re.search(r"\d\s*[-+*/%]", text):
        return text
    return None


# ---------------------------------------------------------------- timers, alarms and clock phrasing
_DURATION = r"\d+(?:\.\d+)?\s*(?:hours?|hrs?|minutes?|mins?|seconds?|secs?)\b"
_TIMER_SET = re.compile(
    rf"\b(?:set|start|create)\b.*\btimer\b|\btimer for\b|\b{_DURATION}\s*(?:timer|countdown)\b|\bcountdown\b"
    rf"|\b(?:remind|alert|ping|tell) me in\s+{_DURATION}"
)
_ALARM = re.compile(
    r"\b(?:set|create|add)\b.*\balarm\b|\balarm (?:for|at)\b|\bwake me(?: up)? at\b"
    r"|\bremind me (?:at|on|tomorrow|tonight|next)\b"
)
_TIMER_STATUS = re.compile(
    r"\b(?:timer status|time left|time remaining|how much time.*(?:timer|left)|how long (?:is )?left"
    r"|(?:is|has) the timer (?:done|finished|up|over|gone off)|check (?:the |my )?timer)\b"
)
_WORLD_TIME = re.compile(r"\btime (?:is it )?(?:right now |now )?in\s+(?!the morning|the evening|the afternoon)[a-z]")


# ---------------------------------------------------------------- answer style hints
_DEEP_THINKING = re.compile(
    r"\bstep[- ]by[- ]step\b|\bthink (?:carefully|hard|it through|deeply|about it)\b|\bwork (?:it|this) out\b"
    r"|\bprove\b|\bsolve\b|\bderive\b|\b(?:make|create|write) (?:a|me a) plan\b|\bplan (?:a|an|my|the|out)\b"
    r"|\bpros and cons\b|\bcompare\b|\bdebug\b|\bpuzzle\b|\briddle\b|\blogic(?:al)? problem\b"
)
_QUANTITY_QUESTION = re.compile(r"\bhow (?:many|much|long|far|fast|old)\b|\bwhat is the (?:total|difference|average)\b")
_FIRST_PERSON = re.compile(r"\b(?:i|i'm|im|i've|my|me|mine|we|our|us)\b")
_TIME_SENSITIVE = re.compile(
    r"\bwho (?:is|are|was) (?:the )?(?:current |new |present )?(?:president|prime minister|pm|ceo|chancellor|king|queen|pope"
    r"|chief minister|governor|mayor|captain|coach|leader|head|chairman|owner)\b"
    r"|\bwho (?:won|is winning|will win)\b|\b(?:latest|newest|recent|current|upcoming)\b"
    r"|\b(?:price|cost|exchange rate|stock|score|standings|ranking)s? (?:of|for)\b|\brelease date\b"
    r"|\bstill (?:alive|open|available|the)\b|\b20(?:2[4-9]|[3-9]\d)\b"
)


# A question pinned to an earlier year ("who won the 1983 world cup") has a settled answer, unless it also asks about now.
_SETTLED_PAST = re.compile(r"^(?!.*\b(?:current|currently|latest|now|still|recent|upcoming|today)\b).*\b(?:1\d{3}|20(?:[01]\d|2[0-3]))\b")
_QUESTION_START = re.compile(r"(?:who|what|when|where|which|how|is|are|was|were|did|does|do|has|have|can|tell me|give me)\b")


def needs_deep_thinking(message: str) -> bool:
    """Questions that look multi-step (plans, proofs, word problems) are worth the slower thinking mode."""
    text = message.lower()
    if _DEEP_THINKING.search(text):
        return True
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    return len(numbers) >= 2 and len(text) >= 60 and bool(_QUANTITY_QUESTION.search(text))


# Questions about the user themselves ("what is my sister's name", "mera birthday kab hai"). Only saved
# memories and the conversation can answer these, so the model must not guess.
_ABOUT_USER = re.compile(
    r"\b(?:what|who|when|where|which)(?:'s| is| are| was| were)? my\b|\bwho am i\b|\bhow old am i\b|\btell me my\b"
    r"|\bwhere do i (?:live|work|study|stay)\b|\bwhat do i (?:like|love|hate|do|study|prefer)\b"
    r"|\bdo you (?:know|remember) (?:my|me|who i|what i|where i|when i|when my|what my|who my)\b"
    r"|\bmer[aie]\b.*\b(?:kya|kaun|kab|kahan|kahaan) (?:hai|hain|tha|thi|h)\b|\bmain kaun (?:hoon|hun)\b"
    r"|मेर[ाीे].*(?:क्या|कौन|कब|कहाँ|कहां) (?:है|हैं|था|थी)|मैं कौन"
)


def asks_about_user(message: str) -> bool:
    """A question about the user's own details. Messages with numbers are left out: those are usually sums."""
    text = message.lower().strip()
    return not re.search(r"\d", text) and bool(_ABOUT_USER.search(text))


def may_need_current_information(message: str) -> bool:
    """Factual questions whose answer may have changed since the model was trained (not about the user)."""
    text = message.lower().strip()
    is_question = text.endswith("?") or bool(_QUESTION_START.match(text))
    return is_question and bool(_TIME_SENSITIVE.search(text)) and not _FIRST_PERSON.search(text) and not _SETTLED_PAST.search(text)


# ---------------------------------------------------------------- vision (the camera)
_SEAL = r"^(?:(?:hey |ok |okay )?seal[, ]+)?(?:(?:please|can you|could you|will you|would you|now|just|ok|okay)[, ]+)*"
_END = r"(?:[, ]+(?:please|seal|buddy|yaar|bhai|now|for me))*[\s.!?।]*$"
_CAMERA = r"(?:(?:the|your|my) )?(?:camera|webcam|vision)"
_VISION_OFF = re.compile(
    rf"{_SEAL}(?:turn|switch|shut) (?:off {_CAMERA}|{_CAMERA} off){_END}|{_SEAL}{_CAMERA} (?:off|band(?: karo| kar do| kardo| kariye)?|bandh karo){_END}"
    rf"|{_SEAL}(?:stop|don'?t|do not|no more) (?:using|use|looking through|watching through) {_CAMERA}\b"
    r"|कैमरा बंद")
_VISION_ON = re.compile(
    rf"{_SEAL}(?:turn|switch) (?:on {_CAMERA}|{_CAMERA} on){_END}|{_SEAL}{_CAMERA} (?:on|chalu(?: karo| kar do| kariye)?|on karo){_END}"
    rf"|{_SEAL}(?:start|you can start) using {_CAMERA}\b|{_SEAL}you can use {_CAMERA}(?: again)?{_END}|कैमरा (?:चालू|ऑन)")
_VISION_PHOTO = re.compile(rf"{_SEAL}(?:take|click|snap) (?:a |me a |one )?(?:photo|picture|pic|snapshot)\b|\bphoto (?:lo|le lo|khicho|kheencho|click karo)\b"
                           r"|फ़?फोटो (?:लो|खींचो)")
_FACE_ENROLL = re.compile(
    rf"{_SEAL}(?:remember|learn|save|memori[sz]e) (?:my face|how i look|me by my face){_END}|\bmera chehra (?:yaad rakh(?:o|na|iye)|pehchano)\b"
    r"|मेरा चेहरा याद रख")
# "This is my mom" / "this is Rahul" / "remember Rahul's face": only people, so "this is my car" is not a face.
_RELATIONS = (r"mom|mum|mother|mommy|mummy|maa|mumma|dad|father|daddy|papa|dada|dadi|nana|nani|grandma|grandmother|grandpa|grandfather"
              r"|sister|brother|bhai|didi|bhaiya|wife|husband|son|daughter|friend|best friend|girlfriend|boyfriend|uncle|aunt|aunty"
              r"|chacha|chachi|mama|mami|cousin|roommate|teacher|boss|colleague|neighbou?r")
_FACE_ENROLL_OTHER = re.compile(
    rf"{_SEAL}(?:this is|meet|say hi to|say hello to) (?:my )?(?P<rel>{_RELATIONS})(?: (?P<named>[a-z][a-z'-]+))?{_END}"
    rf"|{_SEAL}(?:remember|learn|save) (?P<who>[a-z][a-z' -]{{0,30}}?)(?:'s|s') face{_END}"
    rf"|^(?:ye|yeh) (?:meri |mere )?(?P<hrel>{_RELATIONS}) ha(?:i|in){_END}")
_FACE_FORGET = re.compile(
    rf"{_SEAL}(?:forget|delete|remove|erase) (?:my face|(?P<who>[a-z][a-z' -]{{0,30}}?)(?:'s|s') face|the face of (?P<of>[a-z][a-z' -]{{0,30}})){_END}"
    r"|\bmera chehra bh(?:oo|u)l ja|मेरा चेहरा भूल जा")
_FACE_WHO = re.compile(
    rf"{_SEAL}(?:who(?:'s| is) (?:there|this|here|in front of (?:you|the camera)|with me)|who am i|who are they"
    rf"|(?:(?:can|could|do|will|would) you (?:please |really |actually |even |now |be able to )*|are you able to |(?:please )?try (?:to )?)"
    rf"(?:see|spot|notice|find|detect) (?:me|my face|(?:the|a) (?:face|person)|(?:the )?faces?|any ?one|someone|people)\b(?: (?:in|on|through|at) [a-z ]{{1,30}})?"
    rf"|do you (?:know|recogni[sz]e) (?:me|who (?:this|that) is|this person|them|him|her)|can you see me|do you see me"
    rf"|who do you see|who can you see){_END}"
    r"|^(?:ye |yeh |wahan |vahan |saamne |samne |aage )?kaun hai(?: (?:ye|yeh|wahan|saamne|samne))?\W*$|^main kaun (?:hoon|hun|hu)\W*$"
    r"|^(?:ये |यह |सामने )?कौन है[\s?।]*$|^मैं कौन हूँ[\s?।]*$")
_VISION_READ = re.compile(
    rf"{_SEAL}read (?:this|this out|the note|this note|my note|this page|the page|what(?:'s| is) written|what it says)"
    rf"(?: (?:note|page|paper|card|out|aloud|out loud|to me))*{_END}"
    rf"|{_SEAL}what(?:'s| is| does) this say{_END}|{_SEAL}what does (?:this|that|the note) say{_END}"
    rf"|{_SEAL}what(?:'s| is) written(?: (?:here|on (?:this|it|that)|in (?:this|it|that)))?{_END}"
    r"|^(?:ye|yeh|isko|ise|isse) (?:padh(?:o|iye|ke (?:batao|sunao)|kar (?:batao|sunao))|padhna)\W*$|^(?:isme|is ?me|is par|ispe|is pe) kya likha (?:hai|h)\W*$"
    r"|^kya likha (?:hai|h)\W*$|^padh(?:o|iye|ke sunao)\W*$|^(?:ये |इसे |इसको )?पढ़(?:ो|िए|कर सुनाओ)[\s।]*$|^(?:इसमें |इस पर )?क्या लिखा है[\s?।]*$")
_VISION_LOOK = re.compile(
    rf"{_SEAL}(?:what (?:do|can) you see|what(?:'s| is) in front of (?:you|the camera)|what am i (?:holding|wearing|showing(?: you)?)"
    rf"|look at (?:this|that|me|it)|have a look|take a look|what(?:'s| is) this(?: thing| object)?(?: in my hand)?|what do you think this is"
    rf"|how (?:do|does|did|am) i look(?:ing)?(?: like)?(?: (?:today|now|right now|here|to you))?|what do i look like|do i look [a-z ]{{1,20}}"
    rf"|describe what you see|describe (?:me|what you see (?:through|in) the camera)){_END}"
    # Questions about seeing, looking or the camera: "can you see ...", "try to see ...", "is the camera working".
    rf"|{_SEAL}(?:(?:can|could|do|will|would) you (?:please |really |actually |even |now |be able to )*|are you able to |"
    rf"(?:please )?(?:try|trying|try and|let'?s see if you can) (?:to )?(?:really |actually )?)"
    rf"(?:see|look at|look through|view|notice|spot|check)\b(?!.*\bwhat i mean)(?=.*\b(?:me|your face|face|camera|webcam|anything|something|"
    rf"anyone|someone|any ?one|in front|through)\b|.*\b(?:this|that|it)[\s.?!]*$)"
    rf"|{_SEAL}(?:is|are) (?:the |your |my )?(?:camera|webcam) (?:working|on|open|connected|ready)\b"
    r"|^(?:ab |abhi )?(?:tumhe |aapko |tujhe )?kya dikh (?:raha|rahaa) (?:hai|h)\W*$|^kya dikhta hai\W*$|^(?:ye|yeh|yah) kya hai\W*$"
    r"|^(?:dekho|dekhiye|ise dekho|isko dekho|ye dekho)\W*$|^mere haath (?:mein|me) kya hai\W*$"
    r"|^(?:तुम्हें |आपको )?क्या दिख रहा है[\s?।]*$|^(?:ये|यह) क्या है[\s?।]*$|^(?:देखो|ये देखो)[\s।]*$")


# Speech recognition mishears short commands, especially Hindi ones ("ye padho" -> "ये पर हो"). These are matched loosely, but
# only when the whole message is two to four words, so a normal sentence never triggers the camera.
_NUQTA = "़"
_CAMERA_WORDS = frozenset({"camera", "kamera", "cameras", "webcam", "कैमरा", "कैमरे", "कैमेरा", "केमरा", "कमरा"})
_OFF_WORDS = frozenset({"off", "of", "awf", "ऑफ", "बंद", "बन्द", "band", "bandh", "bund", "bhand"})
_ON_WORDS = frozenset({"on", "ऑन", "चालू", "चालु", "chalu", "chaalu", "shuru", "start"})
_READ_PHRASES = ("ye padho", "yeh padho", "ye padhiye", "isko padho", "ise padho", "ye padh ke batao", "ये पढ़ो", "यह पढ़ो", "ये पढ़िए",
                 "इसे पढ़ो", "इसको पढ़ो")
_LOOK_PHRASES = ("kya dikh raha hai", "kya dikhta hai", "tumhe kya dikh raha hai", "aapko kya dikh raha hai", "isme kya likha hai",
                 "kya likha hai", "क्या दिख रहा है", "इसमें क्या लिखा है", "क्या लिखा है")
_KNOWN_MISHEARINGS = {  # heard -> what was said; each one was heard in real use or is a close sibling of it
    "ये पर हो": "vision_read", "ये पड़ो": "vision_read", "ये पाओ": "vision_read", "ये पढो": "vision_read", "यह पर हो": "vision_read",
    "ये बढ़ो": "vision_read", "ये परो": "vision_read", "ye pado": "vision_read", "ye pardo": "vision_read", "ye parho": "vision_read",
    "ye padhu": "vision_read", "yeh pado": "vision_read", "ye padho ji": "vision_read", "padiye": "vision_read", "padhiye": "vision_read",
    "पढ़िए": "vision_read", "पढ़िये": "vision_read", "पड़िए": "vision_read", "पर हिए": "vision_read",
}


_DANDA = "।॥"


def _plain(text: str) -> str:
    """Lower case, words only, the nuqta (the dot under ढ़ ड़ फ़) dropped: "ये पढ़ो!" -> "ये पढो"."""
    return " ".join(re.findall(r"[\wऀ-ॿ]+", text.lower().translate({ord(mark): None for mark in _NUQTA + _DANDA}).replace("न्न", "न")))


def _close(heard: str, phrases: tuple[str, ...], threshold: float) -> bool:
    from difflib import SequenceMatcher
    squeezed = heard.replace(" ", "")
    return any(SequenceMatcher(None, squeezed, _plain(phrase).replace(" ", "")).ratio() >= threshold for phrase in phrases)


def _misheard_vision_command(text: str) -> str | None:
    """A vision command that speech recognition got slightly wrong, or None. Only whole messages of two to four words (one
    word only from a short list of known mishearings), so "my GPU is slow today" or "ye kya hai bhai" stay chat."""
    heard = _plain(text)
    words = heard.split()
    if not 1 <= len(words) <= 4:
        return None
    if heard in {_plain(key) for key in _KNOWN_MISHEARINGS}:
        return next(value for key, value in _KNOWN_MISHEARINGS.items() if _plain(key) == heard)
    if len(words) < 2:
        return None
    if len(words) == 2 and words[0] in _CAMERA_WORDS:
        if words[1] in _OFF_WORDS:
            return "vision_off"
        if words[1] in _ON_WORDS:
            return "vision_on"
    if _close(heard, _READ_PHRASES, 0.8):
        return "vision_read"
    if _close(heard, _LOOK_PHRASES, 0.85):
        return "vision_look"
    return None


def vision_command(message: str) -> str | None:
    """The camera request a message makes, or None: 'vision_off', 'vision_on', 'vision_photo', 'face_forget',
    'face_enroll', 'face_who', 'vision_read' or 'vision_look'."""
    text = message.lower().strip()
    if _VISION_OFF.search(text):
        return "vision_off"
    if _VISION_ON.search(text):
        return "vision_on"
    if _FACE_FORGET.search(text):
        return "face_forget"
    if _FACE_ENROLL.search(text) or _FACE_ENROLL_OTHER.search(text):
        return "face_enroll"
    if _VISION_PHOTO.search(text):
        return "vision_photo"
    if _FACE_WHO.search(text):
        return "face_who"
    if _VISION_READ.search(text):
        return "vision_read"
    if _VISION_LOOK.search(text):
        return "vision_look"
    return loose_vision_command(text) or _misheard_vision_command(text)


def face_person(message: str) -> str:
    """Whose face a message is about: "me" for the user, otherwise the name or relation ("mom", "Rahul")."""
    text = message.lower().strip()
    found = _FACE_FORGET.search(text) or _FACE_ENROLL_OTHER.search(text)
    if found:
        groups = found.groupdict()
        relation = groups.get("rel") or groups.get("hrel")
        if relation and groups.get("named"):
            return groups["named"].strip().title()  # "this is my friend rahul" -> Rahul
        who = (relation or groups.get("who") or groups.get("of") or "").strip()
        who = re.sub(r"^(?:my|mera|meri|mere) ", "", who)
        if who and who not in {"my", "me"}:
            return who if relation or who in _RELATION_WORDS else who.title()
    return "me"


_RELATION_WORDS = frozenset(_RELATIONS.split("|"))


def detect_intent(message: str) -> str:
    text = message.lower().strip()
    if text in {"exit", "quit"}:
        return "exit"
    if command := vision_command(message):
        return command
    if is_copy_request(message):
        return "copy"
    if call_me_name(message):
        return "call_me"
    if action := unsupported_action(message):
        return f"{action}_unsupported"
    if _ARITHMETIC.fullmatch(text) or math_expression(text):
        return "calculator"
    if command := reminder_command(message):  # reminders and alarms, before timers: "remind me in 2 hours to drink water"
        return command
    if re.search(r"\b(cancel|stop|clear|reset|end) (the |my )?timer\b", text):
        return "timer_cancel"
    if _TIMER_STATUS.search(text):
        return "timer_status"
    if _TIMER_SET.search(text):
        return "timer_set"
    if re.search(r"\b(start|begin) (the )?(stopwatch|counting)\b", text):
        return "stopwatch_start"
    if re.search(r"\b(stop|pause) (the )?stopwatch\b", text):
        return "stopwatch_stop"
    if re.search(r"\b(reset|clear) (the )?stopwatch\b", text):
        return "stopwatch_reset"
    if re.search(r"\b(stopwatch|elapsed time|seconds have passed|how long has.*passed|how much time has passed)\b", text):
        return "stopwatch_elapsed"
    if re.search(r"\bwhat date is it\b|\b(what('?s| is)|tell me) (the )?(current |today'?s )?date\b"
                 r"|\b(what|which) day is (it|today)\b|\btoday'?s date\b|\bwhat'?s today\b", text):
        return "clock_date"
    if re.search(r"\b(what('?s| is)|tell me) (the )?(current )?time\b|\bwhat time is it\b|\btime now\b", text):
        return "world_time_unsupported" if _WORLD_TIME.search(text) else "clock_time"
    if is_chat_search(text):
        return "chat_search"
    if command := memory_command(text):
        return command
    if is_remember_request(text):
        return "remember"
    if is_explicit_web_request(text):
        return "web"
    return "say" if say_request(text) else "llm"
