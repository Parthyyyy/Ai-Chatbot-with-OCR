"""Reads an answer out loud with Microsoft Edge's free online voices."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from pathlib import Path

import edge_tts

VOICES = {"male": "en-IN-PrabhatNeural", "female": "en-IN-NeerjaNeural"}
KEEP_SECONDS = 600
log = logging.getLogger(__name__)


def speak(text: str, voice: str, folder: Path) -> str | None:
    """Save the speech and return its file name, or None when the voice service can't be reached."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.mp3"):
        if time.time() - old.stat().st_mtime > KEEP_SECONDS:
            old.unlink(missing_ok=True)
    name = f"{uuid.uuid4().hex}.mp3"
    try:
        asyncio.run(edge_tts.Communicate(text, VOICES.get(voice, VOICES["female"])).save(str(folder / name)))
    except Exception:  # the written answer is still useful without sound
        log.exception("Speech failed")
        (folder / name).unlink(missing_ok=True)
        return None
    return name
