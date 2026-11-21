"""Vision on the laptop (Phase 6): seeing through a webcam, reading notes, and knowing faces the user introduced.

Everything runs on this computer. The camera is opened only for the moment a request needs it and closed again;
nothing watches in the background, and frames are never saved unless the user asks for a photo.

The camera sits behind a small interface (``vision.camera.Camera``: one method that returns one frame), so another
camera, such as a phone over Wi-Fi, can plug in later without changing the brain. The heavy libraries (numpy, OpenCV)
are optional and only imported when vision is used, so the text app works without them.
"""
