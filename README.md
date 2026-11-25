# SealOS

SealOS is a local-first, privacy-first personal AI assistant. The long-term goal is a persistent AI companion that remembers what matters, understands context, uses tools, and eventually lives inside a small physical speaker — while the user stays in control of what it knows and does.

> **Status:** early development. SealOS currently runs as a terminal chat app; the core is interface-independent so a desktop app or the speaker device can replace the terminal later. The project is finishing **Phase 1 — Foundation**: making the base reliable, safe and private before adding bigger features. Hardware and automation are planned, not built.

---

## What works today

- **Local chat** with a model running in [Ollama](https://ollama.com) (default `qwen3:8b`). Nothing is sent to a cloud AI. Answers appear word by word as they are generated.
- **Thinks harder only when needed:** multi-step questions (plans, comparisons, word problems, "step by step") use the model's slower thinking mode; everyday questions stay fast.
- **Honest about outdated knowledge:** for questions like "who is the president of…", Seal adds a note that things may have changed and offers to look it up.
- **Honest when unsure:** Seal says when it isn't sure instead of stating a guess as fact, and never guesses your own details ("what's my sister's name?"): if you haven't told it, it says so.
- **Built-in tools that never guess:** calculator (safe — it cannot run code; understands "what's 5 plus 3", "15% of 80", "add 12 and 30"), date and time, stopwatch, countdown timer ("remind me in 10 minutes"). It says plainly that it can't set alarms for a clock time yet.
- **Speaks your language:** Seal answers in the language you write in, including Hindi and Hinglish, or always in one language you choose. Built-in tool replies (timers, calculator, notes) are still in English.
- **Plans and checks hard questions:** for multi-step questions Seal first plans the steps, then answers (using the calculator for any maths), then checks its own answer and corrects it before replying. This is slower, so it only happens for questions that need it.
- **The model can use the tools itself** for requests the built-in rules miss, like "split 1,240 three ways and add a 10% tip" or "set a timer for the length of a football half". It only gets the local tools above, never web search or memory, and its answers use the tools' exact results.
- **Web search** when you ask ("search for…", "look up…", "latest news on…") and when Seal isn't sure it knows something, without asking you each time (set `web_search = "ask"` in `tool_permissions` to be asked first). Only the search words are sent, results are treated as untrusted, numbers that aren't in the results are left out of the answer, and web search can be switched off.
- **Reminders and alarms** (English, Hinglish, Hindi): "remind me tomorrow at 7 am to call mom", "remind me in 2 hours to drink water", "every day at 9 pm remind me to study", "kal subah 7 baje yaad dilana ki gym jaana hai", "wake me up at 6". Seal says the exact date and time and asks yes/no before saving; if you give only a date it asks the time and suggests 9 am. "What are my reminders", "move the form reminder to Friday", "delete it" and "remind me again in 10 minutes" work too. Reminders are saved in your profile, ring on time (a chime, then spoken in voice mode or printed in text mode) and anything missed while Seal was closed is read out at the next start. A tiny timer thread does the watching; the model is never called for it.
- **Offers and check-ins:** when a saved fact holds a future date (an exam, a birthday, a trip) Seal offers once to remind you the day before. `morning_checkin` is off by default. Seal also warns once when the battery is under 15% and not charging. None of this speaks during quiet hours.
- **Everyday helpers:** "copy it" puts the last thing Seal said or read on the Windows clipboard; "call me sir" saves how you want to be addressed (after your yes) and Seal uses it from then on; sums work with number words ("a million plus one", "two lakh minus fifty thousand", English and Hinglish); naming a website ("search izonejobs.com for python jobs") searches that site. Phone calls and WhatsApp messages aren't built yet and are planned for the automation phase.
- **Memory only when you ask:** say "remember that my favourite game is chess" (or in Hindi, "yaad rakhna ki ..."). Each memory records when it was saved and which message it came from. Memory commands reply in the language you use (English, Hinglish or Hindi).
- **Learns from your corrections:** when you tell Seal an answer was wrong ("no, it was Lord's"), it offers to keep the lesson and reads it before answering similar questions. Only lessons you say yes to are kept; "what have you learned" lists them.
- **Conversation history** saved per profile, with the time of each message. Older messages are moved to monthly archive files, never deleted, and you can search them all: "what did I say about pizza last week?"
- **Safe storage:**
  - Files are written atomically.
  - A damaged file is moved to a `recovery` folder instead of being overwritten.
  - Older file formats are backed up before being upgraded.
- **Clear failures:** if Ollama is off, slow, or missing the model, SealOS says exactly what's wrong. The built-in tools keep working.
- **Voice on the laptop (new, being tested):** `python app.py --voice` lets you talk to Seal with the laptop microphone and hear it answer, sentence by sentence while it thinks. `--voice --hands-free` waits for a wake phrase ("hey seal", "wake up seal", "I'm home, Seal"...). Speech is recognised by Whisper on your own computer; nothing is sent anywhere.
- **Logs** go to a file (`data/logs/sealos.log`), not the chat screen.

## Requirements

- Python **3.10 or newer** (developed on 3.12)
- [Ollama](https://ollama.com) installed and running
- The model pulled once: `ollama pull qwen3:8b`

## Quick start

```
git clone https://github.com/dikshant9999/SealOS.git
cd SealOS
python -m pip install -r requirements.txt
ollama pull qwen3:8b
python app.py
```

At startup SealOS checks that Ollama is reachable and the model is installed. Type `quit` or `exit` to leave.

### Things to try

| You type | What happens |
|---|---|
| `12 * (3 + 4)` or `what's 15% of 80` | Calculator answers (no model involved) |
| `what time is it?` | Local clock |
| `set a timer for 10 minutes` / `time left` | Countdown timer |
| `remember that my favourite game is chess` | Saved to memory, with when and where it came from |
| `what did I say about pizza last week?` | Searches your past chats and answers from what it finds |
| `no, it was Lord's` (after a wrong answer) | Seal asks to keep the lesson for next time |
| `search for qwen3 benchmarks` | Web search for just "qwen3 benchmarks" |
| `explain how rainbows form` | Answered by the local model |

### Talking to Seal

Voice needs a few extra packages and a voice model (about 340 MB for Kokoro), downloaded once:

```
python -m pip install -r requirements-voice.txt
python -m voice.download kokoro
python app.py --voice
```

- **Push to talk** (`--voice`): press Enter, speak, and Seal stops listening when you pause. You can still type a message instead.
- **Hands-free** (`--voice --hands-free`): say a wake phrase, then your request, or both in one breath ("hey Seal, what's the time?"). "I'm home, Seal" and "Daddy's home, Seal" get a welcome home. Say "goodbye" after a wake phrase, or press Ctrl+C, to stop.
- **Voices:** Kokoro sounds the most human (male: `bm_george` and Hindi `hm_omega`; female, with `seal_gender = "female"`: `bf_isabella` and `hf_beta`). `voice_english` and `voice_hindi` still win when set. Piper (`python -m voice.download piper`) is lighter. If neither is installed, Seal uses the voices built into Windows. `voice_engine = "off"` gives text-only replies to spoken questions.
- The first run downloads the Whisper speech model (`small`, about 480 MB). The wake phrases use the `tiny` model so listening stays light.

### Letting Seal see

Vision uses your webcam (USB or built in), a local vision model in Ollama, and two small face models, set up once:

```
python -m pip install -r requirements-vision.txt
python -m vision.download
ollama pull qwen2.5vl:7b
python -m vision.camera --list
python -m vision.camera --snap 1
```

`--list` shows the cameras with their `camera_index`; `--snap N` saves one test photo from camera N (default: `camera_index`) in `data/` and prints its brightness and sharpness, so you can see which index is which and whether the picture is dark or blurry.

| Say or type | What happens |
|---|---|
| `what do you see?`, `what am I holding?`, `look at this`, `kya dikh raha hai`, `ye kya hai` | Seal says "Hold it up, I'm looking.", waits two seconds, takes one picture and answers in a sentence or two |
| `read this`, `what does this say`, `ye padho`, `isme kya likha hai` | Seal reads the note exactly as written (Hindi stays in Devanagari, unclear words are marked unclear). Out loud, a long note is read in parts. Then `save this` or `summarise it` work on it |
| `remember my face`, `this is my mom` | After your yes, Seal saves a face embedding (never a photo) under `data/users/<profile>/faces/` |
| `who is there?`, `who am I?`, `kaun hai` | Seal names faces you introduced and says "I don't know this person" for anyone else. It never guesses names |
| `forget my face`, `forget mom's face` | After your yes, the saved embedding is deleted |
| `take a photo` | The only time a picture is saved (in `data/users/<profile>/photos/`) |
| `camera off`, `stop using the camera`, `camera band karo` / `camera on` | Seal stops using the camera until you turn it back on, even after a restart |

The camera opens only for the moment a request needs it and closes again. Seal never watches in the background.

## Settings

All settings are optional. Set them in a `sealos.toml` file in the SealOS folder (copy `sealos.example.toml`; your `sealos.toml` is git-ignored) or as environment variables. Environment variables win over the file.

```toml
# sealos.toml
model = "qwen3:8b"
web_search = false
timezone = "Asia/Kolkata"
```

| Environment variable | File key | Default | Purpose |
|---|---|---|---|
| `SEALOS_MODEL` | `model` | `qwen3:8b` | Ollama model to use |
| `SEALOS_OLLAMA_HOST` | `ollama_host` | Ollama's default (`http://127.0.0.1:11434`) | Ollama address |
| `SEALOS_LLM_TIMEOUT_SECONDS` | `llm_timeout_seconds` | `120` | Maximum wait for a model reply |
| `SEALOS_OLLAMA_HEALTH_TIMEOUT_SECONDS` | `ollama_health_timeout_seconds` | `5` | Maximum wait for the startup check |
| `SEALOS_OLLAMA_KEEP_ALIVE` | `ollama_keep_alive` | `5m` | How long Ollama keeps the model loaded |
| `SEALOS_THINK` | `think` | `auto` | Let thinking models (qwen3) reason before answering: `auto` only for multi-step questions, or `on` / `off`. Thinking is several times slower |
| `SEALOS_TOOLS` | `tools` | `auto` | Let the model call the local tools itself: `auto` only when a message looks like it needs one, or `on` / `off` |
| `SEALOS_PLANNING` | `planning` | `auto` | Plan, answer and self-check hard questions before replying: `auto` only for multi-step questions, or `on` / `off`. Several times slower |
| `SEALOS_LANGUAGE` | `language` | `auto` | Reply language: `auto` follows the language you write in, or a name such as `Hindi` |
| `SEALOS_SEAL_GENDER` | `seal_gender` | `male` | `male` or `female`: Seal's default voices and how it speaks of itself in Hindi and Hinglish (karta / karti hoon) |
| `SEALOS_LANGUAGE_MODEL` | `language_model` | empty | Optional second Ollama model for Hindi and Hinglish messages, e.g. `llama3.1:8b`; the main model still reasons through hard ones |
| `SEALOS_TEMPERATURE` | `temperature` | `0.2` | Model creativity (0–2) for exact work: tool calls, picking out facts to remember, planning |
| `SEALOS_CHAT_TEMPERATURE` | `chat_temperature` | `0.7` | Model creativity (0–2) for chat replies; higher gives more varied wording |
| `SEALOS_WEB_SEARCH` | `web_search` | `on` | `off` / `false` disables all internet search |
| `SEALOS_TOOL_PERMISSIONS` | `tool_permissions` | by risk | Per tool: `allow`, `ask` (Seal asks you first; a direct command counts as yes) or `block`. File: `tool_permissions = { web_search = "block" }`; environment: `web_search=block, stopwatch=ask`. By default lookups and timers are allowed and anything that sends data off your computer asks. Memory has its own tools that you can turn off the same way: `remember`, `correct_memory`, `list_memories`, `explain_memory`, `forget_memory`, `forget_all_memories`, `review_noticed`, `check_saved`, `list_lessons`, `forget_lesson`, `save_lesson` (learning from corrections), `notice_memories` and `search_chats`. The `camera` tool runs only when you ask directly; `camera = "block"` turns it off |
| `SEALOS_WORKSPACE_DIR` | `workspace_dir` | `workspace` in your profile | The only folder the file tools (`list_files`, `read_file`) can read. They never write, and ask you before each use unless `tool_permissions` says otherwise |
| `SEALOS_NOTICE` | `notice` | `on` | Notice things worth remembering in ordinary messages and ask you about them later ("what did you notice"). Nothing is saved until you say yes; `off` turns noticing off |
| `SEALOS_VISION` | `vision` | `on` | `off` / `false` never uses the camera, and "camera on" can't turn it on. Saying "camera off" turns it off until "camera on", across restarts |
| `SEALOS_REMINDER_CONFIRM` | `reminder_confirm` | `true` | Say the exact date and time and ask yes/no before saving a reminder; `false` saves it straight away |
| `SEALOS_QUIET_HOURS` | `quiet_hours` | `23:00-07:00` | No proactive speech (check-in, battery warning, offers) in this range; reminders you set still ring. `off` disables it |
| `SEALOS_MORNING_CHECKIN` | `morning_checkin` | off | A time such as `8:00`: at your first message or wake after it, Seal greets you with today's reminders and what is due soon |
| `SEALOS_WATCH_MAX_MINUTES` | `watch_max_minutes` | `10` | The longest the camera stays open to watch for people ("watch the door", "watch for 20 seconds"); only the small face detector runs, a few times a second |
| `SEALOS_CAMERA_INDEX` | `camera_index` | `0` | Which camera to open (`python -m vision.camera --list`) |
| `SEALOS_VISION_MODEL` | `vision_model` | `qwen2.5vl:7b` | Ollama model that looks at the camera picture |
| `SEALOS_TIMEZONE` | `timezone` | system time | IANA timezone, e.g. `Asia/Kolkata` |
| `SEALOS_USER_ID` | `user_id` | existing legacy profile, else `default` | Which profile to load |
| `SEALOS_DATA_DIR` | `data_dir` | `./data` | Where profiles and logs are stored |
| `SEALOS_HISTORY_LIMIT` | `history_limit` | `200` | Messages kept in active history (older ones are archived) |
| `SEALOS_LOG_TIMINGS` | `log_timings` | off | Log timing details |

`SEALOS_CONFIG_FILE` points SealOS at a different settings file.

Invalid settings stop SealOS at startup with a clear message instead of failing later.

Example (Windows cmd):

```
set "SEALOS_WEB_SEARCH=off"
python app.py
```

## Your data

Everything stays on your machine, under `data/users/<profile>/`:

- `history.json` — recent conversation history
- `history-archive/YYYY-MM.json` — older messages, kept forever
- `memory.json` — things you asked SealOS to remember, with when and where each came from
- `suggestions.json` — things Seal noticed and will ask you about; nothing here is used until you say yes
- `lessons.json` — lessons from your corrections of Seal's answers, each one kept only after you said yes
- `faces/` — face embeddings of people you introduced (lists of numbers, never photos), each one saved only after you said yes
- `photos/` — pictures you asked for with "take a photo"
- `vision.json` — whether you said "camera off"
- `recovery/` — preserved copies of damaged or pre-upgrade files (never deleted automatically)

Logs are in `data/logs/`. Personal data and logs are git-ignored, so they are never committed. A file written by a newer SealOS version is refused and left untouched rather than overwritten.

## Privacy principles

- Local processing by default. The model runs on your computer.
- Nothing goes to the internet except a search you ask for, or one Seal runs because it isn't sure of an answer (switch that off with `web_search = "block"` or make it ask with `"ask"`). Only the search words go. In voice mode, any permission question is asked aloud and answered by voice ("yes", "haan", "no", "nahi").
- Nothing is remembered unless you explicitly ask or say yes. Seal may notice something worth remembering while you chat; it waits in `suggestions.json` until you say yes (saved) or no (deleted), and `notice = false` turns this off.
- If something new clashes with what Seal remembers, it asks before replacing it. "Actually my age is 18" corrects a memory directly.
- You can see and control what Seal remembers: "what do you remember about me", "how do you know my sister's name", "forget my favourite game", "forget everything" (Hindi works too, e.g. "kya yaad hai", "bhool jao"). Seal asks before deleting, and "forget everything" also deletes memory safety copies and lessons. "Forget the lesson about ..." removes one lesson.
- You decide which tools Seal may use: each tool can be allowed, blocked, or set to ask you first (`tool_permissions`).
- After an answer that used tools, Seal says which ones, e.g. `(Used: calculator.)`. Every tool run is logged (tool, outcome, time taken; argument names only, never their values).
- File tools see only your workspace folder. They run in a separate process that is stopped if it takes too long, and paths that lead outside the folder are refused.
- Web results and stored memories are treated as data, never as instructions.
- Passwords, tokens, card or bank numbers and ID numbers are never saved to memory.
- The camera opens only when you ask Seal to look, read or recognise someone, and closes right after. Pictures go only to the local vision model and are never saved unless you say "take a photo". Faces are recognised only for people you introduced with a yes.

## Running the tests

```
python -m pytest -q
```

The tests use temporary profiles and block the real Ollama and the internet. A safety check fails the run if anything in your real `data/users` folder changes.

To also test against your real Ollama (it must be running):

```
set "SEALOS_LIVE_OLLAMA=1"
python -m pytest -m live_ollama -q
set "SEALOS_LIVE_OLLAMA="
```

In PowerShell, use `$env:SEALOS_LIVE_OLLAMA="1"` and `Remove-Item Env:SEALOS_LIVE_OLLAMA` instead.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Terminal entry point (the only terminal-specific code) |
| `core/brain.py` | Coordinates tools, memory, history and the model; `Brain.respond()` returns a structured `ChatResult` for any interface |
| `core/router.py` | Decides between a tool, web search, remember, or the model |
| `core/config.py` | Validated settings (environment variables and `sealos.toml`) |
| `core/logging_setup.py` | Log file setup |
| `core/tool_registry.py`, `core/model_tools.py` | One registry for every tool, and Seal's built-in tools. To add a tool, register a `Tool` in `ToolBox`; set `offered_to_model=False` if only a user command may run it. Arguments are checked against the tool's parameters (type, range, length), and each tool has a time limit (`timeout_seconds`) |
| `core/sandbox.py`, `core/file_tools.py` | Sandbox for risky tools (`isolated=True`: own process, killed on overrun; paths confined to one folder), and the workspace file tools |
| `core/prompt_builder.py` | Builds the model prompt (memories and web results as data) |
| `core/memory_extractor.py`, `core/memory_selector.py` | Extract facts from "remember…" requests; pick relevant memories |
| `core/memory_commands.py`, `core/lessons.py`, `core/chat_search.py` | Listing, explaining and forgetting memories; lessons from corrections; searching old chats |
| `core/phrases.py` | Seal's fixed replies in English, Hinglish and Hindi |
| `llm/ollama_client.py` | Ollama connection, timeouts, error types, startup health check |
| `voice/` | Microphone and listening (`listen.py`), Whisper speech recognition (`transcribe.py`), Seal's voice (`speak.py`), wake phrases (`wake.py`) and the spoken conversation (`session.py`) |
| `vision/` | The camera, opened per request (`camera.py`, any `Camera` with a `capture()` method can replace the webcam), the vision model (`model.py`), face detection and recognition (`faces.py`), what the brain uses (`service.py`) and a model comparison (`compare.py`) |
| `memory/manager.py` | Versioned, crash-safe storage for history and memory |
| `commands/` | Calculator, time tools, web search |
| `tests/` | Automated tests |

Folders such as `speaker/`, `automation/`, `api/`, `desktop/` and `android/` are reserved for future phases and contain no code yet.

## Roadmap

1. **Foundation** ✓ complete
2. **Brain / reasoning** ✓ complete
3. **Tool system** ✓ complete
4. **Memory 2.0** ✓ complete (inspect, explain, correct and forget memories; noticing; lessons; chat search)
5. **Voice on the laptop** ✓ complete (laptop microphone and speakers: wake word, speech in and out, Hindi and Hinglish)
6. **Vision on the laptop** ✓ complete (laptop camera: who is there, what is in front of it, reading a handwritten note; easy to switch off)
7. **Situational context** (built: a small "right now" block with the time of day, battery, camera state, next reminder and time since you last spoke, plus quiet hours; still to come: what Seal hears and sees)
8. **Proactive assistance** (built: reminders and alarms, offers from dates Seal knows, a morning check-in, a low-battery warning; more to come)
9. Reliability and security (proving a request is really you: phone fingerprint, voice checks, safe remote commands), before Seal gets control of anything physical
10. Physical hardware (speaker, microphones, camera with privacy shutter)
11. Automation (fan, TV, speaker and laptop over Wi-Fi/Bluetooth, laptop power-on, email, messages and phone calls on your behalf, all with your permission)
12. Intelligent internet use
13. Possibly a specialised Seal model
14. User experience

## Current limitations

- No graphical interface yet. Voice is new and is still being tested on real microphones.
- Answers come from a small local model and can be wrong or outdated. Ask it to "look up" current information.
- Messages saved before 5 October 2026 have no time, so a search with "last week" can't tell when they were said.
- Chat search matches words, not meanings: "what did I say about food" won't find a message that only says "pizza".
