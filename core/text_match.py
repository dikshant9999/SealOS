"""Simple keyword matching for finding lessons and old conversations about a topic, in English and Hindi."""

import re

# Letters and digits, plus the whole Devanagari block: its vowel signs are not "word" characters to Python.
_WORD = re.compile(r"(?:[^\W_]|[" + chr(0x0900) + "-" + chr(0x097F) + "])+")
# Words that say nothing about a topic. Hindi words are as people type them in Latin letters and in Devanagari.
STOP_WORDS = frozenset("""
a an the and or but if then so to of in on at by for from with about into over under as is are was were be been being
am do does did done have has had having i me my mine myself you your yours we our us he she him her his it its they
them their this that these those what which who whom whose when where why how all any both each few more most other
some such no nor not only own same than too very can could will would shall should may might must just also again
whats hows wheres whos there here out up down off once now ever even still yet really please tell say said says told talk talked talking
mention mentioned ask asked know knew think thought want wanted like get got go went one thing things something anything
seal last week month year today yesterday day days ago time times before earlier chat chats conversation conversations
hai hain tha thi the ho hoon hun mein me main mera meri mere tera teri tere tum tumne tumhe aap aapne maine humne hum
ka ki ke ko se ne bhi aur ya kya kab kahan kaun kaise kyun baare bare baat baatein kaha kahi bola boli wala wali
है हैं था थी थे हो मैं में मेरा मेरी मेरे तुम तुमने आप आपने मैंने हमने हम का की के को से ने भी और या क्या कब कहाँ कौन कैसे क्यों बारे बात कहा
""".split())


def stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s"):
        if len(word) > len(ending) + 2 and word.endswith(ending):
            return word[: -len(ending)]
    return word


def keywords(text: str) -> set[str]:
    """The topic words of a text, lower-cased and roughly stemmed ("pizzas" -> "pizza")."""
    words = set()
    for word in _WORD.findall(text.lower().replace("'s", "")):
        if word in STOP_WORDS or (len(word) < 3 and not word.isdigit()):
            continue
        words.add(stem(word))
    return words


def overlap(topic: set[str], text: str) -> int:
    """How many of the topic words appear in the text."""
    return len(topic & keywords(text))
