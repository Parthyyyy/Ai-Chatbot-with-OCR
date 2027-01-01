"""Web page for the talking document assistant."""

from __future__ import annotations

import logging
import os
import secrets
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory, session

from assistant import Assistant
from documents import SUPPORTED, UnreadableFile, read_file

IDLE_SECONDS = 3600
MAX_VISITORS = 50
MAX_QUESTION = 1000
log = logging.getLogger(__name__)


class Visitors:
    """One assistant for each visitor, forgotten after an hour without use."""

    def __init__(self, make: Callable[[], Assistant]):
        self.make, self.lock = make, Lock()
        self.open: dict[str, tuple[Assistant, float]] = {}

    def get(self, visitor: str | None, create: bool = False) -> Assistant | None:
        with self.lock:
            now = time.monotonic()
            oldest_first = sorted(self.open, key=lambda v: self.open[v][1])
            for other in oldest_first:
                if now - self.open[other][1] > IDLE_SECONDS or len(self.open) > MAX_VISITORS:
                    self.open.pop(other)[0].close()
            if visitor not in self.open:
                if not create or visitor is None:
                    return None
                self.open[visitor] = (self.make(), now)
            assistant = self.open[visitor][0]
            self.open[visitor] = (assistant, now)
            return assistant


def create_app(make_assistant: Callable[[], Assistant], speak: Callable[[str, str, Path], str | None], audio: Path) -> Flask:
    """The model and the voice are passed in, so the tests can run without the internet."""
    app = Flask(__name__)
    # Without SECRET_KEY, a new one is made at each start and open chats are forgotten.
    app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    app.config.update(SESSION_COOKIE_SAMESITE="Lax", MAX_CONTENT_LENGTH=20 * 1024 * 1024)
    visitors = Visitors(make_assistant)

    @app.get("/")
    def home():
        session.setdefault("visitor", uuid.uuid4().hex)
        return render_template("index.html", types=",".join(sorted(SUPPORTED)))

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/files")
    def upload():
        files = [f for f in request.files.getlist("file") if f.filename]
        if not files:
            return jsonify(error="Choose a file first."), 400
        added, problems = [], []
        for file in files:
            name = Path(file.filename.replace("\\", "/")).name[:120]
            with tempfile.TemporaryDirectory() as folder:  # the file itself is not kept
                path = Path(folder) / f"upload{Path(name).suffix.lower()}"
                file.save(path)
                try:
                    text = read_file(path)
                    visitors.get(session.setdefault("visitor", uuid.uuid4().hex), create=True).add(name, text)
                    added.append(name)
                except UnreadableFile as error:
                    problems.append(f"{name}: {error}")
                except Exception:
                    log.exception("Adding a file failed")
                    problems.append(f"{name}: the AI service didn't answer. Check the key and try again.")
        return jsonify(added=added, problems=problems), 200 if added else 422

    @app.post("/questions")
    def ask():
        data = request.get_json(silent=True) or {}
        question = str(data.get("question", "")).strip()
        if not question or len(question) > MAX_QUESTION:
            return jsonify(error=f"Write a question of up to {MAX_QUESTION} characters."), 400
        assistant = visitors.get(session.get("visitor"))
        if assistant is None or not assistant.files:
            return jsonify(error="Add a document first."), 409
        try:
            answer = assistant.ask(question)
        except Exception:
            log.exception("The model failed")
            return jsonify(error="The AI service didn't answer. Try again in a moment."), 502
        sound = speak(answer, str(data.get("voice", "female")), audio) if data.get("sound", True) else None
        return jsonify(answer=answer, audio=f"/audio/{sound}" if sound else None)

    @app.get("/audio/<name>")
    def sound_file(name: str):
        return send_from_directory(audio, name, mimetype="audio/mpeg")

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Files can be up to 20 MB together."), 413

    return app


def main() -> None:
    from waitress import serve

    from assistant import gemini
    from speech import speak

    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    gemini()  # stops here with a clear message when the key is missing
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "5002"))
    print(f"Open http://localhost:{port}")
    audio = Path(tempfile.gettempdir()) / "document-assistant-audio"
    serve(create_app(lambda: Assistant(*gemini()), speak, audio), host=host, port=port)


if __name__ == "__main__":
    main()
