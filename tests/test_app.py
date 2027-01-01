import io

import pytest


def add(client, text, name="notes.txt"):
    return client.post("/files", data={"file": (io.BytesIO(text.encode()), name)})


def ask(client, question, **more):
    return client.post("/questions", json={"question": question, **more})


def test_upload_ask_and_listen(client):
    assert add(client, "The office opens at nine.").json == {"added": ["notes.txt"], "problems": []}
    reply = ask(client, "When does the office open?", voice="male").json
    assert "opens at nine" in reply["answer"] and "From notes.txt" in reply["answer"]
    assert client.get(reply["audio"]).data == b"sound"


def test_sound_can_be_turned_off(client):
    add(client, "Hello there")
    assert ask(client, "Hello?", sound=False).json["audio"] is None


def test_visitors_never_see_each_others_documents(app):
    first, second = app.test_client(), app.test_client()
    add(first, "The secret salary is 900")
    add(second, "The canteen closes at four")
    assert "salary" in ask(first, "salary").json["answer"]
    assert "900" not in ask(second, "What is the secret salary?").json["answer"]


def test_question_without_a_document(client):
    assert ask(client, "Hi").status_code == 409


@pytest.mark.parametrize("question", ["", "  ", "x" * 1001])
def test_empty_and_very_long_questions(client, question):
    assert ask(client, question).status_code == 400


def test_bad_files_are_explained_and_good_ones_kept(client):
    files = [(io.BytesIO(b"fine text"), "good.txt"), (io.BytesIO(b"MZ"), "bad.exe"), (io.BytesIO(b"junk"), "bad.pdf")]
    reply = client.post("/files", data={"file": files})
    assert reply.status_code == 200 and reply.json["added"] == ["good.txt"] and len(reply.json["problems"]) == 2
    assert add(client, "x", "only.exe").status_code == 422


def test_model_errors_stay_private(client):
    add(client, "make it fail")
    reply = ask(client, "make it fail")
    assert reply.status_code == 502 and "secret" not in reply.json["error"]


def test_audio_route_serves_only_audio(client):
    assert client.get("/audio/../app.py").status_code == 404
    assert client.get("/audio/..%2Fapp.py").status_code == 404


def test_page_opens(client):
    page = client.get("/").data
    assert b"Talking document assistant" in page and b".docx" in page
