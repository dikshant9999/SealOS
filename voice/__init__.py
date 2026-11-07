"""Voice on the laptop (Phase 5): hearing with Whisper, speaking with a local text-to-speech engine, and wake phrases.

Everything runs on this computer. The heavy libraries (numpy, sounddevice, faster-whisper, kokoro-onnx, piper)
are optional and only imported when voice mode starts, so the text app works without them.
"""
