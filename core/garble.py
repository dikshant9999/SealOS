"""Telling that a transcript is noise: speech recognition sometimes turns mumbling into plausible-looking words
("तो जो जो दिदे देवन यूस्त"), and a chat model or a web search then "explains" them. Seal asks to hear it again instead.

Conservative on purpose: real Hindi, Hinglish and English sentences must never be called garbled, so only clear signs count.
"""

import re

_TOKEN = re.compile(r"[\wऀ-ॿ]+")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
# Very common Hindi words (Devanagari): a real sentence has several, a mis-heard string of loanword-like syllables has few.
COMMON_HINDI = frozenset("""
मैं मैंने मुझे मेरा मेरी मेरे हम हमें हमारा तू तुम तुम्हें तुम्हारा आप आपको आपका आपकी आपके यह ये वह वो उसे उन इन इस उस कौन क्या कब कहाँ कहां कैसे क्यों कितना कितने कितनी
है हैं था थे थी थीं हूँ हूं हो हुआ हुई हुए होगा होगी होंगे रहा रही रहे गया गई गए गयी करना करो करें कर किया की के का को से में पर और या लेकिन तो भी ही नहीं न मत
बहुत थोड़ा ज़्यादा कम अब फिर आज कल अभी यहाँ यहां वहाँ वहां जब तब जो जैसे कोई कुछ सब सभी एक दो तीन चार पांच दस बात काम घर दिन रात सुबह शाम समय नाम पानी खाना
चाहिए चाहता चाहती सकता सकती सकते बताओ बताइए बता सुनाओ सुनो देखो दिखाओ बोलो बोल कहो कह लो दो दे ले चलो चल आओ आ जाओ जा रखो रख याद पूछ पूछो लिखो पढ़ो समझाओ
अच्छा ठीक हाँ हां जी जी हाँ नमस्ते धन्यवाद शुक्रिया माफ़ कीजिए कृपया प्लीज़ साथ लिए लिये बारे बाद पहले तक ऊपर नीचे अंदर बाहर
""".split())


def looks_garbled(message: str) -> bool:
    """True only for clear noise: a word that mixes scripts, the same word three times in a row, or a longer Devanagari sentence in which
    almost no word is an ordinary Hindi word."""
    tokens = _TOKEN.findall(message)
    if not tokens:
        return False
    if any(_DEVANAGARI.search(token) and _LATIN.search(token) for token in tokens):
        return True
    lowered = [token.lower() for token in tokens]
    if any(lowered[index] == lowered[index + 1] == lowered[index + 2] for index in range(len(lowered) - 2)):
        return True
    devanagari = [token for token in tokens if _DEVANAGARI.search(token)]
    if len(devanagari) >= 5 and len(devanagari) >= 0.8 * len(tokens):
        known = sum(token in COMMON_HINDI for token in devanagari)
        return known < len(devanagari) / 3
    return False


def unsure_transcript(avg_logprob: float | None, no_speech_prob: float | None = None) -> bool:
    """Whisper's own doubt: a very low average log-probability, or "probably not speech", means it should not be acted on."""
    if avg_logprob is not None and avg_logprob < -1.4:
        return True
    return no_speech_prob is not None and no_speech_prob > 0.8 and (avg_logprob is None or avg_logprob < -0.9)
