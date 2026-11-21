"""Putting text on the clipboard: the Windows clipboard through ctypes (nothing to install), else the platform's own tool."""

import subprocess
import sys


class ClipboardError(RuntimeError):
    pass


def _windows_copy(text: str) -> None:
    import ctypes
    from ctypes import wintypes
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    data = (text.replace("\r\n", "\n").replace("\n", "\r\n") + "\0").encode("utf-16-le")
    if not user32.OpenClipboard(None):
        raise ClipboardError("The clipboard is busy.")
    try:
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
        if not handle:
            raise ClipboardError("No memory for the clipboard.")
        pointer = kernel32.GlobalLock(handle)
        ctypes.memmove(pointer, data, len(data))
        kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT
            raise ClipboardError("The clipboard did not accept the text.")
    finally:
        user32.CloseClipboard()


def copy_text(text: str) -> None:
    """Put the text on the clipboard. Raises ClipboardError when that is not possible."""
    if not text:
        raise ClipboardError("There is nothing to copy.")
    if sys.platform == "win32":
        _windows_copy(text)
        return
    for command in (["pbcopy"], ["xclip", "-selection", "clipboard"], ["wl-copy"]):
        try:
            subprocess.run(command, input=text.encode("utf-8"), check=True, timeout=5)
            return
        except (OSError, subprocess.SubprocessError):
            continue
    raise ClipboardError("No clipboard tool is available.")
