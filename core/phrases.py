"""Seal's fixed replies (memory, lessons, chat search) in English, Hinglish and Hindi (Devanagari).

These replies are written by Seal itself, not the model, so they are translated here. The reply style comes from
the user's message (core.prompt_builder.detect_reply_style): None for English, "hinglish" or "devanagari".
"""

import re

PHRASES = {
    # Saving and correcting memories
    "got_it": ("Got it. I'll remember {facts}.",
               "Theek hai, yaad rakhung{a|i}: {facts}.",
               "ठीक है, याद रखूँग{ा|ी}: {facts}।"),
    "already_knew": ("I already knew your {name} is {value}.",
                     "Mujhe pehle se pata hai ki aapka {name} {value} hai.",
                     "मुझे पहले से पता है कि आपका {name} {value} है।"),
    "updated": ("Updated your {name}: {value} (was {old}).",
                "Aapka {name} badal diya: {value} (pehle {old} tha).",
                "आपका {name} बदल दिया: {value} (पहले {old} था)।"),
    "kept": ("Okay, I kept your {name} as {old}.",
             "Theek hai, aapka {name} {old} hi rakha hai.",
             "ठीक है, आपका {name} {old} ही रखा है।"),
    "clash_queued": ("You told me before that your {name} is {old}. I'll ask you later whether {value} should replace it.",
                     "Aapne pehle bataya tha ki aapka {name} {old} hai. Baad mein poochung{a|i} ki kya {value} uski jagah le.",
                     "आपने पहले बताया था कि आपका {name} {old} है। बाद में पूछूँग{ा|ी} कि क्या {value} उसकी जगह ले।"),
    "nothing_to_remember": ("I couldn't find a clear fact to remember in that. Try something like: remember that my favourite game is chess.",
                            "Isme yaad rakhne layak koi saaf baat nahi mili. Aise boliye: yaad rakhna ki mera favourite game chess hai.",
                            "इसमें याद रखने लायक कोई साफ़ बात नहीं मिली। ऐसे बोलिए: याद रखना कि मेरा पसंदीदा खेल शतरंज है।"),
    "save_failed": ("I couldn't save that to memory right now, so I won't remember it.",
                    "Abhi ise memory mein save nahi kar paa{ya|yi}, isliye ye yaad nahi rahega.",
                    "अभी इसे मेमोरी में सेव नहीं कर पा{या|ई}, इसलिए यह याद नहीं रहेगा।"),
    "memory_error": ("I couldn't open my memory right now, so nothing was changed.",
                     "Abhi memory khul nahi paayi, isliye kuch nahi badla.",
                     "अभी मेमोरी खुल नहीं पाई, इसलिए कुछ नहीं बदला।"),
    # Listing and explaining memories
    "list_empty": ("I don't have anything saved about you yet. Say \"remember that ...\" to save something.",
                   "Abhi aapke baare mein kuch save nahi hai. Kuch save karna ho toh boliye \"yaad rakhna ki ...\".",
                   "अभी आपके बारे में कुछ सेव नहीं है। कुछ सेव करना हो तो बोलिए \"याद रखना कि ...\"।"),
    "list_header": ("Here's what I remember about you:",
                    "Mujhe aapke baare mein ye yaad hai:",
                    "मुझे आपके बारे में यह याद है:"),
    "list_footer": ("That's {count} {things}. Say \"how do you know ...\" to see where one came from, or \"forget ...\" to remove it.",
                    "Kul {count} cheezein. Kahan se pata chala, ye dekhne ke liye \"tumhe kaise pata ...\" boliye, ya hatane ke liye \"... bhool jao\".",
                    "कुल {count} चीज़ें। कहाँ से पता चला, यह देखने के लिए \"तुम्हें कैसे पता ...\" बोलिए, या हटाने के लिए \"... भूल जाओ\"।"),
    "explain_not_saved": ("I don't have that saved in my memory. If I said it, it came from our conversation or from what my model "
                          "learned in training, and it could be wrong.",
                          "Ye meri memory mein save nahi hai. Agar maine kaha tha, toh wo hamari baat-cheet se ya model ki training se aaya, "
                          "aur galat bhi ho sakta hai.",
                          "यह मेरी मेमोरी में सेव नहीं है। अगर मैंने कहा था, तो वह हमारी बातचीत से या मॉडल की ट्रेनिंग से आया, "
                          "और गलत भी हो सकता है।"),
    "explain_unknown": ("I saved your {name} ({value}) before I started recording where memories come from, so I can't tell you when.",
                        "Aapka {name} ({value}) maine tab save kiya tha jab main ye record nahi kart{a|i} t{ha|hi} ki baat kahan se aayi, "
                        "isliye kab ka hai ye nahi bata sakt{a|i}.",
                        "आपका {name} ({value}) मैंने तब सेव किया था जब मैं यह रिकॉर्ड नहीं कर{ता|ती} {था|थी} कि बात कहाँ से आई, "
                        "इसलिए कब का है यह नहीं बता सक{ता|ती}।"),
    "explain_said": ("I saved your {name} ({value}){when} because you said: \"{message}\".",
                     "Aapka {name} ({value}) maine{when} save kiya kyunki aapne kaha tha: \"{message}\".",
                     "आपका {name} ({value}) मैंने{when} सेव किया क्योंकि आपने कहा था: \"{message}\"।"),
    "explain_asked": ("I saved your {name} ({value}){when} because you asked me to.",
                      "Aapka {name} ({value}) maine{when} save kiya kyunki aapne kaha tha.",
                      "आपका {name} ({value}) मैंने{when} सेव किया क्योंकि आपने कहा था।"),
    "explain_when": (" on {date}", " {date} ko", " {date} को"),
    # Forgetting
    "forget_none": ("I don't have anything saved about that. Say \"what do you remember about me\" to see the list.",
                    "Iske baare mein kuch save nahi hai. Poori list ke liye boliye \"tumhe kya yaad hai\".",
                    "इसके बारे में कुछ सेव नहीं है। पूरी सूची के लिए बोलिए \"तुम्हें क्या याद है\"।"),
    "forget_too_many": ("That matches a lot of my memories. Tell me which one, like: forget my favourite game.",
                        "Ye bahut saari yaadon se milta hai. Bataiye kaunsi, jaise: mera favourite game bhool jao.",
                        "यह बहुत सारी यादों से मिलता है। बताइए कौन सी, जैसे: मेरा पसंदीदा खेल भूल जाओ।"),
    "forget_kept": ("Okay, I'll keep it.", "Theek hai, rehne det{a|i} hoon.", "ठीक है, रहने दे{ता|ती} हूँ।"),
    "need_to_ask": ("I need to ask you before forgetting anything, so I kept it.",
                    "Kuch bhoolne se pehle mujhe aapse poochna padta hai, isliye rehne diya.",
                    "कुछ भूलने से पहले मुझे आपसे पूछना पड़ता है, इसलिए रहने दिया।"),
    "forget_done": ("Done. I've forgotten {items}.", "Ho gaya. Maine {items} bhula diya.", "हो गया। मैंने {items} भुला दिया।"),
    "forget_item": ("your {name} ({value})", "aapka {name} ({value})", "आपका {name} ({value})"),
    "and": (" and ", " aur ", " और "),
    "forget_all_empty": ("I don't have anything saved about you, so there's nothing to forget.",
                         "Aapke baare mein kuch save hi nahi hai, toh bhoolne ko kuch nahi.",
                         "आपके बारे में कुछ सेव ही नहीं है, तो भूलने को कुछ नहीं।"),
    "forget_all_kept": ("Okay, I'll keep everything.", "Theek hai, sab kuch rehne det{a|i} hoon.", "ठीक है, सब कुछ रहने दे{ता|ती} हूँ।"),
    "forget_all_done": ("Done. I've forgotten all {count} {things} I remembered about you.",
                        "Ho gaya. Aapke baare mein yaad saari {count} cheezein bhula di.",
                        "हो गया। आपके बारे में याद सारी {count} चीज़ें भुला दीं।"),
    # Things Seal noticed ("to ask" list)
    "review_empty": ("I haven't noticed anything new to ask you about.",
                     "Poochne layak kuch naya notice nahi kiya.",
                     "पूछने लायक कुछ नया नोटिस नहीं किया।"),
    "review_need_ask": ("I noticed {count} {things}, but I can only save them after asking you.",
                        "Maine {count} cheezein notice ki hain, par aapse pooche bina save nahi kar sakt{a|i}.",
                        "मैंने {count} चीज़ें नोटिस की हैं, पर आपसे पूछे बिना सेव नहीं कर सक{ता|ती}।"),
    "review_saved": ("Saved {items}.", "Save kar liya: {items}.", "सेव कर लिया: {items}।"),
    "review_nothing_saved": ("I didn't save anything.", "Kuch save nahi kiya.", "कुछ सेव नहीं किया।"),
    "review_deleted": ("I deleted the {count} you said no to.",
                       "Jin {count} ke liye aapne mana kiya, wo hata diye.",
                       "जिन {count} के लिए आपने मना किया, वे हटा दिए।"),
    "pending_note": ("I noticed {count} {things} you might want me to remember. Say \"what did you notice\" to go through them.",
                     "Maine {count} cheezein notice ki hain jo shayad aap yaad rakhwana chahein. Dekhne ke liye boliye \"kya notice kiya\".",
                     "मैंने {count} चीज़ें नोटिस की हैं जो शायद आप याद रखवाना चाहें। देखने के लिए बोलिए \"क्या नोटिस किया\"।"),
    # "Did you save it?"
    "check_first": ("I only save things when you ask, like: remember that my favourite game is chess.",
                    "Main tabhi save kart{a|i} hoon jab aap kahein, jaise: yaad rakhna ki mera favourite game chess hai.",
                    "मैं तभी सेव कर{ता|ती} हूँ जब आप कहें, जैसे: याद रखना कि मेरा पसंदीदा खेल शतरंज है।"),
    "check_saved": ("Yes, I saved {items}.", "Haan, save kar liya: {items}.", "हाँ, सेव कर लिया: {items}।"),
    "check_noted": ("Not yet. I noted {items} to ask you about. Say \"what did you notice\" and I'll save it if you say yes.",
                    "Abhi nahi. Maine {items} note kiya hai, poochne ke liye. \"kya notice kiya\" boliye, haan kahenge toh save kar dung{a|i}.",
                    "अभी नहीं। मैंने {items} नोट किया है, पूछने के लिए। \"क्या नोटिस किया\" बोलिए, हाँ कहेंगे तो सेव कर दूँग{ा|ी}।"),
    "check_waiting": ("Nothing from your last message. I have noted {items}, but that's not saved yet. "
                      "Say \"what did you notice\" and I'll save it if you say yes.",
                      "Pichle message se kuch nahi. Maine {items} note kiya hai, par wo abhi save nahi hai. "
                      "\"kya notice kiya\" boliye, haan kahenge toh save kar dung{a|i}.",
                      "पिछले मैसेज से कुछ नहीं। मैंने {items} नोट किया है, पर वह अभी सेव नहीं है। "
                      "\"क्या नोटिस किया\" बोलिए, हाँ कहेंगे तो सेव कर दूँग{ा|ी}।"),
    "check_nothing": ("No, I didn't save anything from that. Say \"remember that ...\" and I will.",
                      "Nahi, usme se kuch save nahi kiya. \"yaad rakhna ki ...\" boliye, toh kar dung{a|i}.",
                      "नहीं, उसमें से कुछ सेव नहीं किया। \"याद रखना कि ...\" बोलिए, तो कर दूँग{ा|ी}।"),
    # Lessons from corrections
    "lesson_kept": ("Thanks for correcting me. I'll remember that next time.",
                    "Sudhaarne ke liye shukriya. Agli baar yaad rakhung{a|i}.",
                    "सुधारने के लिए शुक्रिया। अगली बार याद रखूँग{ा|ी}।"),
    "lesson_declined": ("Okay, I won't keep that as a lesson.",
                        "Theek hai, ise sabak ki tarah nahi rakhung{a|i}.",
                        "ठीक है, इसे सबक की तरह नहीं रखूँग{ा|ी}।"),
    "lesson_queued": ("I'll ask you later whether to keep that as a lesson.",
                      "Baad mein poochung{a|i} ki ise sabak ki tarah rakhun ya nahi.",
                      "बाद में पूछूँग{ा|ी} कि इसे सबक की तरह रखूँ या नहीं।"),
    "lessons_empty": ("I haven't learned any lessons yet. When I get something wrong, correct me and I'll ask to keep the lesson.",
                      "Abhi tak koi sabak nahi seekha. Jab main galti karun, mujhe sudhaar dijiye, main sabak rakhne ka poochung{a|i}.",
                      "अभी तक कोई सबक नहीं सीखा। जब मैं गलती करूँ, मुझे सुधार दीजिए, मैं सबक रखने का पूछूँग{ा|ी}।"),
    "lessons_header": ("Here's what I've learned from your corrections:",
                       "Aapke sudhaar se maine ye seekha hai:",
                       "आपके सुधार से मैंने यह सीखा है:"),
    "lessons_footer": ("That's {count} {lessons}. Say \"forget the lesson about ...\" to remove one.",
                       "Kul {count} sabak. Koi hatana ho toh boliye \"... wala sabak bhool jao\".",
                       "कुल {count} सबक। कोई हटाना हो तो बोलिए \"... वाला सबक भूल जाओ\"।"),
    "lesson_forget_none": ("I don't have a lesson about that. Say \"what have you learned\" to see them.",
                           "Iske baare mein koi sabak nahi hai. Saare dekhne ke liye boliye \"kya seekha\".",
                           "इसके बारे में कोई सबक नहीं है। सारे देखने के लिए बोलिए \"क्या सीखा\"।"),
    "lesson_forget_done": ("Done. I've forgotten {count} {lessons}.",
                           "Ho gaya. {count} sabak bhula diye.",
                           "हो गया। {count} सबक भुला दिए।"),
    # Searching old chats
    "search_no_topic": ("What should I look for? For example: what did I say about pizza last week?",
                        "Kya dhoondun? Jaise: maine pichle hafte pizza ke baare mein kya kaha tha?",
                        "क्या ढूँढूँ? जैसे: मैंने पिछले हफ़्ते पिज़्ज़ा के बारे में क्या कहा था?"),
    "search_none": ("I couldn't find anything about {topic} in our past chats{period}.",
                    "Hamari purani baaton mein {topic} ke baare mein kuch nahi mila{period}.",
                    "हमारी पुरानी बातों में {topic} के बारे में कुछ नहीं मिला{period}।"),
    "search_period": (" from {period}", " ({period})", " ({period})"),
    "search_when": ("(That was {when}.)", "(Ye baat {when} ki hai.)", "(यह बात {when} की है।)"),
    "search_failed": ("I couldn't open our old chats right now.",
                      "Abhi purani baatein khul nahi paayi.",
                      "अभी पुरानी बातें खुल नहीं पाईं।"),
    # Yes/no questions ("Seal wants to ... Allow? y/n" in English)
    "ask_replace": (None, "Aapka {name} ({old}) badal kar {value} kar doon?", "आपका {name} ({old}) बदलकर {value} कर दूँ?"),
    "ask_replace_both": (None, "Aapka {name} ({old}) hata kar sirf {value} rakhun? (nahi = dono rakhung{a|i})",
                         "आपका {name} ({old}) हटाकर सिर्फ़ {value} रखूँ? (नहीं = दोनों रखूँग{ा|ी})"),
    "ask_remember": (None, "Yaad rakhun ki aapka {name} {value} hai?{noticed}", "याद रखूँ कि आपका {name} {value} है?{noticed}"),
    "ask_noticed_from": (None, " (aapne kaha tha: \"{message}\")", " (आपने कहा था: \"{message}\")"),
    "ask_forget": (None, "{items} bhool jaun?", "{items} भूल जाऊँ?"),
    "ask_forget_all": (None, "Aapke baare mein yaad sab kuch ({count} cheezein) bhool jaun?",
                       "आपके बारे में याद सब कुछ ({count} चीज़ें) भूल जाऊँ?"),
    "ask_keep_lesson": (None, "Ye sabak agli baar ke liye rakhun: \"{lesson}\"?", "यह सबक अगली बार के लिए रखूँ: \"{lesson}\"?"),
    "ask_forget_lessons": (None, "Ye sabak bhool jaun: {lessons}?", "यह सबक भूल जाऊँ: {lessons}?"),
}

_STYLE_INDEX = {None: 0, "hinglish": 1, "devanagari": 2}
_GENDER_MARKUP = re.compile(r"\{([^{}|]*)\|([^{}|]*)\}")  # {masculine|feminine}; a {placeholder} has no "|"
_gender = "male"


def set_gender(gender: str) -> None:
    """Which self-forms say() uses in Hindi and Hinglish ("male" or "female"). The brain sets it once from the settings."""
    global _gender
    _gender = gender


def say(key: str, style: str | None = None, gender: str | None = None, **values) -> str | None:
    """The phrase in the given reply style, filled in. Falls back to English; None if there is no such phrase.

    Seal's own gendered forms are written {masculine|feminine} (rakh{unga|ungi}) and resolved for ``gender``
    (default: the one set with set_gender).
    """
    options = PHRASES[key]
    text = options[_STYLE_INDEX.get(style, 0)] or options[0]
    if text is None:
        return None
    side = 2 if (gender or _gender) == "female" else 1
    return _GENDER_MARKUP.sub(lambda match: match.group(side), text).format(**values)


def things(count: int, style: str | None = None) -> str:
    return ("thing" if count == 1 else "things") if style is None else ""


def lessons_word(count: int) -> str:
    return "lesson" if count == 1 else "lessons"
