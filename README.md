# Talking document assistant

[![CI](https://github.com/Parthyyyy/Ai-Chatbot-with-OCR/actions/workflows/ci.yml/badge.svg)](https://github.com/Parthyyyy/Ai-Chatbot-with-OCR/actions/workflows/ci.yml)

Add a document, ask about it, and a 3D assistant says the answer out loud. Scanned pages and photos work too: their text is read with OCR.

## What it does

- Reads PDF, Word and text files, scanned PDFs, and JPG or PNG photos.
- Answers only from your documents, and says so when the answer isn't there.
- Speaks the answer with one of two voices, while the 3D head moves its mouth to the sound.
- Keeps every visitor's documents apart and forgets them after an hour without use.

```mermaid
flowchart LR
  F[File] --> T{Has text?}
  T -->|yes| S[Split into passages]
  T -->|no, it's a picture| O[Tesseract OCR] --> S
  S --> V[(ChromaDB)]
  Q[Question] --> V -->|4 best passages| G[Gemini] --> A[Answer]
  A --> E[Edge voice] --> H[3D head]
```

## Run it

You need a free [Gemini API key](https://aistudio.google.com/apikey).

With Docker, which includes the OCR program:

```
docker build -t document-assistant .
docker run -p 5002:5002 -e GOOGLE_API_KEY=your-key document-assistant
```

Or with Python 3.12 and [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html), which is only needed for scans and photos:

```
pip install -r requirements.txt
cp .env.example .env        # then add your key
python app.py
```

Open http://localhost:5002.

## Where things are

| File | Job |
|---|---|
| `documents.py` | Turns files into text, with OCR when needed |
| `assistant.py` | Finds passages and asks Gemini |
| `speech.py` | Turns the answer into sound |
| `app.py` | Web server and visitor sessions |
| `static/avatar.js` | 3D head and mouth movement |

## Check a change

```
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests use a stand-in for Gemini, so they need no key.

## Good to know

- Your documents' text is sent to Google, and the answers to Microsoft's online voice service. Don't use it for private papers.
- OCR reads English by default. Blurry photos give poor results.
- There is no sign-in. Put a login in front of it before opening it to the internet.

## Background

It grew out of an HR document assistant I built during an internship at Intelliatech Solutions in 2025, which used Ollama and AWS Polly. The 3D heads were made with Ready Player Me.
