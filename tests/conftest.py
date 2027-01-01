import re
import zlib

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app import create_app
from assistant import Assistant


class WordEmbeddings(Embeddings):
    """Compares texts by shared words. Small and repeatable, so tests need no download."""

    def embed_query(self, text):
        vector = [0.0] * 1024
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 1024] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class EchoModel(GenericFakeChatModel):
    """Answers with the passages it was given, so tests can see what reached the model."""

    messages: object = iter(())

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if "make it fail" in messages[-1].content:
            raise RuntimeError("secret-key-123 rejected")
        self.messages = iter([AIMessage(messages[-1].content)])
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.fixture
def app(tmp_path):
    def speak(text, voice, folder):
        folder.mkdir(exist_ok=True)
        (folder / f"{voice}.mp3").write_bytes(b"sound")
        return f"{voice}.mp3"

    return create_app(lambda: Assistant(WordEmbeddings(), EchoModel()), speak, tmp_path / "audio")


@pytest.fixture
def client(app):
    return app.test_client()
