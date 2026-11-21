"""The vision model: a local Ollama model that looks at one frame and describes it or reads the writing in it.

Each call sends one picture with the request and nothing else, so what Seal sees goes only to the local model.
"""

import re

from vision.camera import encode_jpeg

NO_TEXT = "NO_TEXT"
UNCLEAR = "[unclear]"
DESCRIBE_TOKENS = 160
READ_TOKENS = 1500

_LANGUAGE = {
    None: "Answer in English.",
    "hinglish": "Answer in Hinglish (Hindi written in Latin letters), and address the user respectfully as \"aap\".",
    "devanagari": "Answer in Hindi in Devanagari script, and address the user respectfully as \"आप\".",
}

DESCRIBE_PROMPT = """This is a photo from my webcam, taken just now. I asked you: "{question}"

Answer like a warm friend speaking out loud: one or two short sentences, no lists, no markdown.
Say only what you can actually see in the photo. If you can't make something out, say so instead of guessing.
Don't name anyone or guess who a person is.
If I ask how I look, describe what you see in a kind, neutral way (expression, hair, clothes, the room behind me) and don't judge
looks, age, weight or health. {language}"""

READ_PROMPT = f"""Transcribe exactly the text that is written or printed in this photo.

Rules:
- Copy the words exactly as written, line by line, in their original language and script. Hindi stays in Devanagari.
- Do not summarise, translate, correct spelling, explain, or add anything of your own.
- If a word can't be read clearly, write {UNCLEAR} in its place instead of guessing.
- Ignore text that is cut off at the edge of the photo, and things that are not writing.
- Output only the transcribed text, nothing before or after it.
- If there is no readable writing in the photo, output exactly: {NO_TEXT}"""

_PREAMBLE = re.compile(
    r"^\s*(?:here(?:'s| is) (?:the )?(?:exact )?(?:transcription|transcribed text|text)[^:\n]*:|"
    r"(?:the )?(?:transcription|transcribed text|text in the (?:image|photo))[^:\n]*:|sure[,!.][^\n]*:)\s*",
    re.IGNORECASE)
_FENCE = re.compile(r"^\s*```[^\n]*\n(.*?)\n?```\s*$", re.DOTALL)
_UNCLEAR_MARKS = re.compile(r"\[(?:unclear|illegible|unreadable|\?+)\]|\(unclear\)", re.IGNORECASE)


def clean_transcription(text: str) -> str:
    """The model's transcription without code fences, "Here is the text:" lead-ins or stray markdown; "" for no text."""
    text = text.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    text = _PREAMBLE.sub("", text, count=1)
    text = _UNCLEAR_MARKS.sub(UNCLEAR, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    lines = [line.rstrip() for line in text.strip().splitlines()]
    text = "\n".join(lines).strip().strip('"').strip()
    if not text or text.strip(" .").upper() == NO_TEXT or text.upper().startswith(NO_TEXT):
        return ""
    return text


class OllamaVision:
    """A vision model served by the local Ollama, e.g. qwen2.5vl:7b."""

    def __init__(self, model: str, generator=None):
        from llm.ollama_client import generate
        self.model = model
        self.generator = generator or generate

    def _ask(self, frame, prompt: str, max_tokens: int) -> str:
        image = encode_jpeg(frame)
        return self.generator([{"role": "user", "content": prompt, "images": [image]}], model=self.model, think=False,
                              max_tokens=max_tokens)

    def describe(self, frame, question: str, style: str | None = None) -> str:
        """One or two short sentences answering the user's question about what is in front of the camera."""
        prompt = DESCRIBE_PROMPT.format(question=question.strip()[:300], language=_LANGUAGE.get(style, _LANGUAGE[None]))
        return self._ask(frame, prompt, DESCRIBE_TOKENS).strip()

    def transcribe(self, frame) -> str:
        """Exactly what is written in the frame ("" when there is no writing); unclear words are marked [unclear]."""
        return clean_transcription(self._ask(frame, READ_PROMPT, READ_TOKENS))
