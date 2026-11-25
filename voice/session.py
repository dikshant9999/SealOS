"""Voice mode: talk to Seal with the laptop's microphone and hear the answer.

Push-to-talk (default): press Enter and speak; Seal stops listening when you go quiet. Typing a message works too.
Hands-free (--hands-free): Seal waits for a wake phrase such as "hey seal" and then listens.
"""

import logging
import re
import threading
import time
from contextlib import contextmanager
from typing import Callable

from core.garble import unsure_transcript
from core.spoken import yes_no
from voice.listen import ListenSettings
from voice.speak import SpeechQueue
from voice.text import SpeechSplitter
from voice.wake import greeting_for, match_wake_phrase

logger = logging.getLogger(__name__)

REMINDER_PATIENCE_SECONDS = 90  # a reminder waits this long for you to finish speaking, then is said anyway
SPEECH_TAIL_SECONDS = 0.3  # the room still rings for a moment after the speaker stops; the microphone stays muted through it

EXIT_WORDS = {"exit", "quit", "goodbye seal", "bye seal", "go to sleep seal", "seal go to sleep"}


def _is_exit(text: str) -> bool:
    return " ".join(text.lower().replace(",", " ").replace(".", " ").replace("!", " ").split()) in EXIT_WORDS


class VoiceSession:
    def __init__(self, brain, hear: Callable[[], object], transcriber, speech: SpeechQueue | None,
                 show: Callable[[str], None] = print, clock=None, mic=None, sleep=time.sleep):
        self.brain, self.hear, self.transcriber, self.speech = brain, hear, transcriber, speech
        self.show, self.clock = show, clock
        # mic has mute(), unmute() and user_speaking (voice.listen.Microphone): Seal never listens to its own voice, and a
        # reminder never talks over you.
        self.mic, self._sleep = mic, sleep
        self._turn = threading.RLock()  # held while an answer is being worked out, so a reminder waits for it
        self._mute_lock, self._mute_depth = threading.Lock(), 0
        self.last_unsure = False  # the last recording was dropped because Whisper doubted it
        self._prompt = ""  # the prompt line waiting for input right now, so a reminder can redraw it after it has spoken
        brain.spoken = True  # answers are heard aloud: one or two short sentences unless the user asks for more
        brain.announce = self.say  # "Hold it up, I'm looking." is spoken before the camera opens
        if hasattr(brain, "aside"):
            brain.aside = self.deliver_aside  # a watch's "someone just came in" is said by the voice session
        # Permission questions are asked aloud and answered by voice ("yes", "haan", "nahi"), not typed.
        brain.confirm = self.confirm
        if getattr(brain, "toolbox", None) is not None:
            brain.toolbox.confirm = self.confirm

    @contextmanager
    def _muted(self):
        """The microphone is off while Seal speaks, and what it captured in the meantime is thrown away."""
        if self.mic is None:
            yield
            return
        with self._mute_lock:
            self._mute_depth += 1
            if self._mute_depth == 1:
                self.mic.mute()
        try:
            yield
        finally:
            self._sleep(SPEECH_TAIL_SECONDS)
            with self._mute_lock:
                self._mute_depth -= 1
                if self._mute_depth == 0:
                    self.mic.unmute()

    def say(self, text: str) -> None:
        """Print and speak a line Seal says on its own (not a model answer)."""
        self.show(f"\nSeal: {text}")
        self.hint_for_answer(text)
        if self.speech is not None:
            with self._muted():
                self.speech.say(text)
                self.speech.wait()

    def hint_for_answer(self, text: str) -> None:
        """Seal just asked a question in English ("When should I remind you?"): the answer is probably English too, so the
        transcriber prefers English for the next clip. A question in Hindi or Hinglish (Devanagari) gives no such hint."""
        if text.rstrip().endswith("?") and not re.search(r"[ऀ-ॿ]", text) and hasattr(self.transcriber, "hint_language"):
            self.transcriber.hint_language = "en"

    def confirm(self, tool, arguments: dict) -> bool:
        """Ask a yes/no permission question aloud and listen for the answer. Anything but a clear yes is a no."""
        question = arguments.get("question") or f"Seal wants to {tool.describe(arguments)}. Allow?"
        question = re.sub(r"\s*\(?y/n\)?\s*$", "", question)
        for attempt in range(2):
            self.say(question if attempt == 0 else "Sorry, was that a yes or a no?")
            heard = self.listen_once()
            if not heard:
                heard = self.listen_once()  # nothing came back (an empty recording): listen once more before asking again
            answer = yes_no(heard)
            if answer is not None:
                self.show(f"You said: {heard}")
                return answer
        if not arguments.get("says_declined"):  # otherwise the caller says it ("Okay, I didn't set it."): only one line
            self.say("I didn't catch a clear yes, so I'll leave it.")
        return False

    def deliver_reminder(self, reminder) -> None:
        """Called by the scheduler thread when a reminder is due: a chime, then Seal says it (queued behind anything being said)."""
        self.deliver_aside(self.brain.reminder_text(reminder), chime_first=True)
        self.brain.reminder_flow.after_fire([reminder])

    def deliver_aside(self, text: str, speak: bool = True, chime_first: bool = False) -> None:
        """Something Seal says on its own from another thread (a reminder, "someone just came in"): after you finish speaking and
        after any answer in progress, with the microphone muted, on a line of its own with the prompt drawn again afterwards."""
        from core.chime import chime
        waited = 0.0
        while self.mic is not None and self.mic.user_speaking and waited < REMINDER_PATIENCE_SECONDS:
            self._sleep(0.1)  # you are in the middle of a sentence: let you finish, then say it
            waited += 0.1
        with self._turn:  # and not in the middle of an answer either
            with self._muted():
                prompt = self._prompt
                if chime_first:
                    chime()
                if prompt:
                    self.show("")  # leave the prompt line first: the reminder gets a line of its own
                self.show(f"\nSeal: {text}")
                if self.speech is not None and speak:
                    self.speech.say(text)  # through the same speaker as every answer (Kokoro, Piper or Windows, as set up)
                    self.speech.wait()
                if prompt and self._prompt == prompt:
                    self.show_inline("\n" + prompt)  # and the prompt is drawn again below it

    def listen_once(self) -> str:
        """Record one utterance and return it as text ("" if nothing was understood)."""
        self.show("\n(Listening... speak now)")
        audio = self.hear()
        self.log_recording(audio)
        if audio is None:
            return ""
        self.show("(Got it.)")
        text, _language = self.transcriber.transcribe(audio)
        self.last_unsure = False
        if not text.strip():
            logger.info("Whisper heard nothing in a %.1f s recording.", len(audio) / 16000)
        if text.strip() and unsure_transcript(*getattr(self.transcriber, "last_confidence", (None, None))):
            self.last_unsure = True  # Whisper itself doubted this: noise or a mumble, not something to act on
            logger.info("Dropped a transcript Whisper was unsure about: %r", text[:60])
            return ""
        return text.strip()

    def log_recording(self, audio) -> None:
        """Write the levels of each recording to the log: an empty answer can then be explained (too quiet, cut short, or no
        speech heard at all) instead of guessed at."""
        report = getattr(self.mic, "last_report", None) or {}
        if audio is None:
            logger.info("Recording: nothing kept (%s). Room noise %.4f, start threshold %.4f, loudest sound %.4f.", report.get("result", "unknown"),
                        report.get("noise", 0.0), report.get("threshold", 0.0), report.get("peak", 0.0))
        else:
            logger.info("Recording: %.1f s, peak %.3f, average %.4f (room noise %.4f, start threshold %.4f).", report.get("seconds", len(audio) / 16000),
                        report.get("peak", 0.0), report.get("average", 0.0), report.get("noise", 0.0), report.get("threshold", 0.0))

    def answer(self, message: str) -> None:
        """Ask the brain and speak the answer sentence by sentence as it streams in."""
        with self._turn:  # a reminder that fires meanwhile waits until the answer is done
            self._answer(message)

    def _answer(self, message: str) -> None:
        for line in getattr(self.brain, "proactive_lines", lambda: [])():
            self.say(line)  # spoken before the answer: check-in, battery warning, offers (never in quiet hours)
        splitter, shown = SpeechSplitter(), []

        def on_text(piece: str) -> None:
            if not shown:
                piece = piece.lstrip()
                if not piece:
                    return
                self.show_inline("\nSeal: ")
            shown.append(piece)
            self.show_inline(piece)
            if self.speech is not None:
                for sentence in splitter.feed(piece):
                    self.speech.say(sentence)

        result = self.brain.respond(message, on_text=on_text, on_status=lambda note: self.show(f"\n({note})"))
        if not result.streamed:  # answered without streaming (a built-in command, or an error)
            text = result.text
            self.show(f"\nSeal: {text}")
            if self.speech is not None:
                for sentence in splitter.feed(text + "\n"):
                    self.speech.say(sentence)
        else:
            self.show("")
        if self.speech is not None:
            for sentence in splitter.finish():
                self.speech.say(sentence)
        self.hint_for_answer(str(getattr(result, "text", "") or ""))  # "When should I remind you?" -> the next clip is probably English
        for note in result.notes():
            self.show(f"\n{note}")  # notes such as "(Used: calculator.)" are shown, not spoken
        if self.speech is not None:
            with self._muted():
                self.speech.wait()  # don't listen while Seal is still talking, or it hears itself

    def show_inline(self, text: str) -> None:
        print(text, end="", flush=True) if self.show is print else self.show(text)

    def push_to_talk(self, read: Callable[[str], str] = input) -> int:
        """Enter = speak, typed text = a normal message, "quit" = leave."""
        self.show("\n(Voice mode. Press Enter and speak, or type a message. Say or type 'quit' to leave.)")
        while True:
            self._prompt = "You (Enter to talk): "
            try:
                typed = read("\n" + self._prompt).strip()
            except EOFError:
                return 0
            finally:
                self._prompt = ""
            message = typed or self.listen_once()
            if not message:
                if self.last_unsure:
                    self.say("Sorry, I didn't catch that. Can you say it again?")
                else:
                    self.show("\n(I didn't catch that.)")
                continue
            if not typed:
                self.show(f"You said: {message}")
            if _is_exit(message):
                self.say("Goodbye, sir.")
                return 0
            self.answer(message)

    def hands_free(self, wake_transcriber, phrases, hear_any: Callable[[], object]) -> int:
        """Wait for a wake phrase, then take a request. Runs until a goodbye phrase or Ctrl+C."""
        self.show(f"\n(Hands-free. Say one of: {', '.join(phrases)}. Press Ctrl+C to stop.)")
        while True:
            audio = hear_any()
            if audio is None:
                continue
            heard, _language = wake_transcriber.transcribe(audio)
            found = match_wake_phrase(heard, phrases)
            if found is None:
                continue  # someone talking, not to Seal
            phrase, request = found
            logger.info("Woken by %r.", phrase)
            if len(request.split()) >= 2:  # "hey seal, what's the time" in one breath
                self.show(f"\nYou said: {request}")
                message = request
            else:
                hour = self.clock.now().hour if self.clock is not None else 12
                self.say(greeting_for(phrase, hour))
                message = self.listen_once()
                if not message:
                    continue
                self.show(f"You said: {message}")
            if _is_exit(message):
                self.say("Goodbye, sir.")
                return 0
            self.answer(message)


def run_voice(brain, settings, *, hands_free: bool = False) -> int:
    """Set up the microphone, Whisper and the voice, then talk. Missing pieces are explained, not crashed on."""
    from voice.listen import Microphone
    from voice.speak import VoiceUnavailable, make_speaker
    from voice.transcribe import WhisperTranscriber
    try:
        from voice.listen import resolve_device
        microphone = Microphone(resolve_device(settings.microphone))
    except (ImportError, OSError, ValueError) as error:
        print(f"Voice mode needs a microphone and the voice extras ({error}). "
              "Install them with: python -m pip install -r requirements-voice.txt")
        return 1
    try:
        print(f"(Loading the speech model '{settings.speech_model}'. The first time it downloads, which can take a few minutes.)")
        transcriber = WhisperTranscriber(settings.speech_model, settings.speech_device, settings.speech_language,
                                         languages=settings.voice_languages, fallback_model=settings.speech_fallback_model)
        print(f"(Speech model: {transcriber.model_name} on {transcriber.device}. Microphone: {microphone.device_name or 'default'}.)")
        wake_transcriber = WhisperTranscriber(settings.wake_model, settings.speech_device, settings.speech_language, "Hey Seal.",
                                         languages=settings.voice_languages) \
            if hands_free else None
    except ImportError:
        print("Voice mode needs faster-whisper. Install the extras with: python -m pip install -r requirements-voice.txt")
        return 1
    try:
        speaker = make_speaker(settings)
    except VoiceUnavailable as error:
        print(f"(Seal will answer in text only: {error})")
        speaker = None
    speech = SpeechQueue(speaker) if speaker is not None else None
    if speaker is not None:
        print(f"(Voice: {speaker.name}.)")
    session = VoiceSession(brain, microphone.listen, transcriber, speech, clock=getattr(brain, "clock", None), mic=microphone)
    for line in getattr(brain, "startup_notes", lambda: [])():
        session.say(line)  # "While you were away: ..."
    from app import start_reminders
    scheduler = start_reminders(brain, session.deliver_reminder)
    try:
        if hands_free:
            waiting = ListenSettings(start_timeout=10 ** 9, max_seconds=12)
            return session.hands_free(wake_transcriber, settings.wake_phrases, lambda: microphone.listen(waiting))
        return session.push_to_talk()
    except KeyboardInterrupt:
        print("\nSeal: Goodbye.")
        return 0
    finally:
        if scheduler is not None:
            scheduler.stop()
        if getattr(brain, "watch_flow", None) is not None:
            brain.watch_flow.close()  # the camera is never left open
        if speech is not None:
            speech.close()
        microphone.close()
