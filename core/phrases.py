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
    # Calling the user something, copying, and what Seal can't do yet
    "ask_call_me": (None, "Aapko {name} kehkar bulaun?", "आपको {name} कहकर बुलाऊँ?"),
    "call_me_done": ("Okay, I'll call you {name} from now on.", "Theek hai, ab se main aapko {name} kahung{a|i}.",
                     "ठीक है, अब से मैं आपको {name} कहूँग{ा|ी}।"),
    "call_me_kept": ("Okay, I won't change what I call you.", "Theek hai, jaise bulata tha waise hi bulaung{a|i}.",
                     "ठीक है, जैसे बुलाता था वैसे ही बुलाऊँग{ा|ी}।"),
    "call_me_cant_ask": ("I need your yes before I change what I call you, and I can't ask here, so I left it.",
                         "Naam badalne se pehle mujhe aapki haan chahiye, aur yahan pooch nahi sakt{a|i}, isliye chhod diya.",
                         "नाम बदलने से पहले मुझे आपकी हाँ चाहिए, और यहाँ पूछ नहीं सकत{ा|ी}, इसलिए छोड़ दिया।"),
    "copied": ("Copied.", "Copy kar diya.", "कॉपी कर दिया।"),
    "nothing_to_copy": ("There's nothing to copy yet.", "Abhi copy karne ke liye kuch nahi hai.", "अभी कॉपी करने के लिए कुछ नहीं है।"),
    "copy_failed": ("I couldn't copy that to the clipboard.", "Clipboard par copy nahi kar paa{ya|yi}.", "क्लिपबोर्ड पर कॉपी नहीं कर पा{या|ई}।"),
    "phone_unsupported": ("I can't make phone calls yet, that's planned for the automation phase.",
                          "Main abhi phone call nahi kar sakt{a|i}, ye automation phase mein aayega.",
                          "मैं अभी फ़ोन कॉल नहीं कर सकत{ा|ी}, यह ऑटोमेशन फ़ेज़ में आएगा।"),
    "messaging_unsupported": ("I can't send WhatsApp or other messages yet, that's planned for the automation phase.",
                              "Main abhi WhatsApp ya dusre message nahi bhej sakt{a|i}, ye automation phase mein aayega.",
                              "मैं अभी व्हाट्सऐप या दूसरे मैसेज नहीं भेज सकत{ा|ी}, यह ऑटोमेशन फ़ेज़ में आएगा।"),
    # After a web search: numbers the results do not contain are never passed on
    "numbers_missing": ("I couldn't find that number in what I searched, so I won't guess one.",
                        "Jo number aap puchh rahe hain wo mujhe search mein nahi mila, isliye andaza nahi lagaung{a|i}.",
                        "जो नंबर आप पूछ रहे हैं वो मुझे सर्च में नहीं मिला, इसलिए अंदाज़ा नहीं लगाऊँग{ा|ी}।"),
    "numbers_left_out": ("I left out figures I couldn't confirm.", "Jo aankde confirm nahi hue, unhe chhod diya.",
                         "जो आँकड़े कन्फ़र्म नहीं हुए, उन्हें छोड़ दिया।"),
    # Unclear or game-move input (mostly mis-heard speech): ask instead of searching
    "unclear_input": ("Sorry, I didn't catch what you meant. Could you say it again?",
                      "Maaf kijiye, samajh nahi aaya aap kya kehna chahte hain. Phir se boliye?",
                      "माफ़ कीजिए, समझ नहीं आया आप क्या कहना चाहते हैं। फिर से बोलिए?"),
    "chess_move": ("That sounds like a chess move, but I can't play or keep track of a board yet. What did you want to ask?",
                   "Ye chess ki chaal lagti hai, par main abhi chess khel ya board yaad nahi rakh sakt{a|i}. Aap kya poochna chahte the?",
                   "यह शतरंज की चाल लगती है, पर मैं अभी शतरंज खेल या बोर्ड याद नहीं रख सकत{ा|ी}। आप क्या पूछना चाहते थे?"),
    # Vision: said just before the camera opens
    "look_announce": ("Hold it up, I'm looking.", "Saamne rakhiye, main dekh rah{a|i} hoon.", "सामने रखिए, मैं देख रह{ा|ी} हूँ।"),
    "read_announce": ("Hold it up to the camera, I'm reading.", "Camera ke saamne rakhiye, main padh rah{a|i} hoon.",
                      "कैमरे के सामने रखिए, मैं पढ़ रह{ा|ी} हूँ।"),
    "face_announce": ("Look at the camera for a second.", "Ek second camera ki taraf dekhiye.", "एक सेकंड कैमरे की तरफ़ देखिए।"),
    "photo_announce": ("Smile, taking the photo.", "Smile kijiye, photo le rah{a|i} hoon.", "मुस्कुराइए, फ़ोटो ले रह{ा|ी} हूँ।"),
    # Vision: switching the camera off and on
    "camera_off_done": ("Okay, camera off. I won't use it until you say \"camera on\".",
                        "Theek hai, camera band. Jab tak aap \"camera on\" nahi kahenge, main use nahi karung{a|i}.",
                        "ठीक है, कैमरा बंद। जब तक आप \"कैमरा चालू\" नहीं कहेंगे, मैं उसे इस्तेमाल नहीं करूँग{ा|ी}।"),
    "camera_already_off": ("My camera's already off. Say \"camera on\" when you want me to look.",
                           "Camera pehle se band hai. Jab dikhana ho, \"camera on\" boliye.",
                           "कैमरा पहले से बंद है। जब दिखाना हो, \"कैमरा चालू\" बोलिए।"),
    "camera_on_done": ("Camera's on. Ask me to look whenever you like.", "Camera on hai. Jab chahein, dikhaiye.",
                       "कैमरा चालू है। जब चाहें, दिखाइए।"),
    "camera_is_off": ("My camera is off, so I can't look. Say \"camera on\" when you want me to.",
                      "Mera camera band hai, isliye dekh nahi sakt{a|i}. Dekhna ho toh \"camera on\" boliye.",
                      "मेरा कैमरा बंद है, इसलिए देख नहीं सकत{ा|ी}। देखना हो तो \"कैमरा चालू\" बोलिए।"),
    "camera_disabled": ("Vision is turned off in your settings (vision = false), so I can't use the camera.",
                        "Settings mein vision band hai (vision = false), isliye camera use nahi kar sakt{a|i}.",
                        "सेटिंग्स में विज़न बंद है (vision = false), इसलिए कैमरा इस्तेमाल नहीं कर सकत{ा|ी}।"),
    "camera_failed": ("I couldn't look just now. {reason}", "Abhi dekh nahi paa{ya|yi}. {reason}", "अभी देख नहीं पा{या|ई}। {reason}"),
    # Vision: reading a note
    "read_intro": ("It says:", "Isme likha hai:", "इसमें लिखा है:"),
    "read_nothing": ("I can't see any writing. Could you hold it a little closer to the camera?",
                     "Mujhe koi likhawat nahi dikh rahi. Thoda camera ke paas laayiye?",
                     "मुझे कोई लिखावट नहीं दिख रही। थोड़ा कैमरे के पास लाइए?"),
    "read_dark": ("I can't see any writing because the picture is too dark. Could you turn on a light or move to a brighter spot?",
                  "Tasveer bahut andheri hai, isliye likhawat nahi dikh rahi. Roshni kijiye ya kisi ujaale mein aaiye?",
                  "तस्वीर बहुत अँधेरी है, इसलिए लिखावट नहीं दिख रही। रोशनी कीजिए या किसी उजाले में आइए?"),
    "read_blurry": ("I can't read it because the picture is blurry. Could you hold the paper still, a bit further from the camera?",
                    "Tasveer dhundhli hai, isliye padh nahi paa{ya|yi}. Kagaz ko sthir rakhiye, camera se thoda door?",
                    "तस्वीर धुंधली है, इसलिए पढ़ नहीं पा{या|ई}। काग़ज़ को स्थिर रखिए, कैमरे से थोड़ा दूर?"),
    "read_more": ("That's the first part. Shall I go on?", "Ye pehla hissa tha. Aage padhun?", "यह पहला हिस्सा था। आगे पढ़ूँ?"),
    "photo_saved": ("Done, I took a photo and saved it as {name}.", "Ho gaya, photo le li aur {name} naam se save kar di.",
                    "हो गया, फ़ोटो ले ली और {name} नाम से सेव कर दी।"),
    # Vision: faces
    "ask_face_me": (None, "Aapka chehra yaad rakhun? Main sirf chehre ki pehchaan (embedding) save karung{a|i}, photo nahi.",
                    "आपका चेहरा याद रखूँ? मैं सिर्फ़ चेहरे की पहचान (embedding) सेव करूँग{ा|ी}, फ़ोटो नहीं।"),
    "ask_face_other": (None, "Ye chehra {who} ke naam se yaad rakhun? Sirf pehchaan (embedding) save hogi, photo nahi.",
                       "यह चेहरा {who} के नाम से याद रखूँ? सिर्फ़ पहचान (embedding) सेव होगी, फ़ोटो नहीं।"),
    "face_none": ("I can't see a face right now. Look at the camera and ask me again.",
                  "Abhi koi chehra nahi dikh raha. Camera ki taraf dekh kar phir boliye.",
                  "अभी कोई चेहरा नहीं दिख रहा। कैमरे की तरफ़ देखकर फिर बोलिए।"),
    "face_saved_me": ("Got it, I'll know your face now. Only the face embedding is saved, never a photo.",
                      "Theek hai, ab main aapka chehra pehchan lung{a|i}. Sirf pehchaan save hui hai, photo nahi.",
                      "ठीक है, अब मैं आपका चेहरा पहचान लूँग{ा|ी}। सिर्फ़ पहचान सेव हुई है, फ़ोटो नहीं।"),
    "face_saved_other": ("Got it, I'll know {who} from now on. Only the face embedding is saved, never a photo.",
                         "Theek hai, ab main {who} ko pehchan lung{a|i}. Sirf pehchaan save hui hai, photo nahi.",
                         "ठीक है, अब मैं {who} को पहचान लूँग{ा|ी}। सिर्फ़ पहचान सेव हुई है, फ़ोटो नहीं।"),
    "face_declined": ("Okay, I didn't save anything.", "Theek hai, maine kuch save nahi kiya.", "ठीक है, मैंने कुछ सेव नहीं किया।"),
    "face_cant_ask": ("I need your yes before I save a face, and I can't ask here, so I didn't save it.",
                      "Chehra save karne se pehle mujhe aapki haan chahiye, aur yahan pooch nahi sakt{a|i}, isliye save nahi kiya.",
                      "चेहरा सेव करने से पहले मुझे आपकी हाँ चाहिए, और यहाँ पूछ नहीं सकत{ा|ी}, इसलिए सेव नहीं किया।"),
    "face_too_many": ("I can see more than one face I don't know. Ask me again with only {who} in front of the camera.",
                      "Mujhe ek se zyada anjaan chehre dikh rahe hain. Sirf {who} camera ke saamne hon, tab phir boliye.",
                      "मुझे एक से ज़्यादा अनजान चेहरे दिख रहे हैं। सिर्फ़ {who} कैमरे के सामने हों, तब फिर बोलिए।"),
    "face_is_known": ("I already know that face as {who}.", "Ye chehra main {who} ke roop mein pehle se jaant{a|i} hoon.",
                      "यह चेहरा मैं {who} के रूप में पहले से जानत{ा|ी} हूँ।"),
    "who_nobody": ("I don't see anyone in front of me right now.", "Abhi mere saamne koi nahi dikh raha.",
                   "अभी मेरे सामने कोई नहीं दिख रहा।"),
    "who_unknown": ("I don't know this person.", "Main is insaan ko nahi jaant{a|i}.", "मैं इस इंसान को नहीं जानत{ा|ी}।"),
    "who_people": ("I can see {people}.", "Mujhe {people} dikh rahe hain.", "मुझे {people} दिख रहे हैं।"),
    "who_someone_unknown": ("someone I don't know", "koi anjaan", "कोई अनजान"),
    "who_you": ("you", "aap", "आप"),
    "who_you_named": ("you, {name}", "aap, {name}", "आप, {name}"),
    "who_and": (" and ", " aur ", " और "),
    "who_am_i_named": ("You're {name}.", "Aap {name} hain.", "आप {name} हैं।"),
    "who_am_i_face": ("I know your face, but you haven't told me your name yet.",
                      "Main aapka chehra pehchant{a|i} hoon, par aapne abhi apna naam nahi bataya.",
                      "मैं आपका चेहरा पहचानत{ा|ी} हूँ, पर आपने अभी अपना नाम नहीं बताया।"),
    "who_am_i_unknown": ("I don't recognise you yet. Say \"remember my face\" if you'd like me to.",
                         "Main abhi aapko pehchan nahi pa rah{a|i}. Chahein toh \"mera chehra yaad rakho\" boliye.",
                         "मैं अभी आपको पहचान नहीं पा रह{ा|ी}। चाहें तो \"मेरा चेहरा याद रखो\" बोलिए।"),
    "ask_forget_face": (None, "{who} ka chehra bhool jaun?", "{who} का चेहरा भूल जाऊँ?"),
    "forget_face_none": ("I don't have {whose} face saved.", "Mere paas {who} ka chehra save nahi hai.", "मेरे पास {who} का चेहरा सेव नहीं है।"),
    "forget_face_done": ("Done, I've forgotten {whose} face.", "Ho gaya, maine {who} ka chehra bhula diya.",
                         "हो गया, मैंने {who} का चेहरा भुला दिया।"),
    "forget_face_kept": ("Okay, I kept it.", "Theek hai, rehne diya.", "ठीक है, रहने दिया।"),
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
