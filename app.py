"""Raise Hand: an interruptible lesson in your own cloned voice.

Everything runs locally:
  - VoiceStudio (http://127.0.0.1:3900)  -> cloned voice (and speech-to-text if set up)
  - Ollama      (http://127.0.0.1:11434) -> answers, grounded in each lesson's guide.md
  - mlx-whisper                          -> small local speech-to-text fallback

Lessons live in lessons/<id>/lesson.json (the script) and lessons/<id>/guide.md (the study guide).
Run:  uvicorn app:app --port 8000   then open http://localhost:8000
"""

import asyncio
import base64
import json
import math
import os
import re
import subprocess
import tempfile
import uuid
from collections import Counter
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

BASE = Path(__file__).parent

# ---------- settings: settings.json next to this file, or environment variables ----------
_cfg = json.loads((BASE / "settings.json").read_text()) if (BASE / "settings.json").exists() else {}
VOICESTUDIO = os.environ.get("VOICESTUDIO_URL", _cfg.get("voicestudio_url", "http://127.0.0.1:3900"))
OLLAMA = os.environ.get("OLLAMA_URL", _cfg.get("ollama_url", "http://127.0.0.1:11434"))
VOICE = os.environ.get("RAISE_HAND_VOICE", _cfg.get("voice", "MyVoice"))          # VoiceStudio profile name or id
LLM_MODEL = os.environ.get("RAISE_HAND_MODEL", _cfg.get("model", "qwen3:1.7b"))  # small enough to share 8 GB
GUIDE_BUDGET = int(_cfg.get("guide_chars", 6000))  # how much of the guide goes into each question
# ------------------------------------------------------------------------------------------

LESSONS = BASE / "lessons"
CACHE = BASE / "cache"
ANSWERS = CACHE / "answers"
ANSWERS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Raise Hand")
app.mount("/media", StaticFiles(directory=CACHE), name="media")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

_voice_cache: dict = {}


async def voice_profile() -> dict:
    """Find the VoiceStudio profile by id or name (case-insensitive)."""
    if _voice_cache:
        return _voice_cache
    async with httpx.AsyncClient(timeout=10) as c:
        voices = (await c.get(f"{VOICESTUDIO}/v1/audio/voices")).json().get("voices", [])
    for v in voices:
        if v.get("type") == "profile" and VOICE.lower() in (str(v.get("id", "")).lower(), str(v.get("name", "")).lower()):
            _voice_cache.update(id=v["id"], name=v["name"])
            return _voice_cache
    raise HTTPException(500, f"Voice profile '{VOICE}' not found in VoiceStudio. Set \"voice\" in settings.json.")


# ---------- lessons ----------
def lesson_ids() -> list:
    if LESSONS.exists():
        ids = sorted(p.name for p in LESSONS.iterdir() if (p / "lesson.json").exists())
        if ids:
            return ids
    raise HTTPException(500, "No lessons found. Add lessons/<name>/lesson.json and guide.md.")


def lesson_dir(lid: str) -> Path:
    if lid not in lesson_ids():
        raise HTTPException(404, f"Unknown lesson '{lid}'")
    return LESSONS / lid


def load_lesson(lid: str) -> dict:
    return json.loads((lesson_dir(lid) / "lesson.json").read_text())


def lesson_cache(lid: str) -> Path:
    d = CACHE / lid
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- the study guide: pick only the sections a question needs ----------
STOP = set("""a an the and or but of to in on at for from by with as is are was were be been being it its this that these those
what which who whom whose why how when where do does did can could would should will shall may might must not no yes
i you he she we they me him her us them my your his our their than then so if there here about into over under up down
out more most less very just also any all some each other such only own same too s t don isn wasn let let's okay
work works worked make makes made happen happens mean means thing things use used using get gets go goes know tell
explain call called kind kinds way ways really much many like good bad big small one two first won win""".split())


def tokens(text: str) -> list:
    out = []
    for w in re.findall(r"[a-z0-9₂]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 4 and w.endswith("ed"):
            w = w[:-2]
        elif len(w) > 4 and w.endswith("es"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


_guide_cache: dict = {}


def guide_chunks(lid: str) -> list:
    """Split guide.md into heading-led sections, each tagged with its Part title."""
    path = lesson_dir(lid) / "guide.md"
    mtime = path.stat().st_mtime if path.exists() else 0
    hit = _guide_cache.get(lid)
    if hit and hit[0] == mtime:
        return hit[1]
    text = path.read_text() if path.exists() else ""
    chunks, part, cur = [], "", []

    def flush():
        body = "\n".join(cur).strip()
        if body:
            chunks.append({"part": part, "text": body, "tok": Counter(tokens(part + " " + body))})

    for line in text.splitlines():
        if line.startswith("# "):
            flush(); cur = [line]; part = line[2:].strip()
        elif line.startswith("## "):
            flush(); cur = [f"({part})", line] if part else [line]
        else:
            cur.append(line)
    flush()
    _guide_cache[lid] = (mtime, chunks)
    return chunks


def relevant_guide(lid: str, question: str, current: str) -> str:
    chunks = guide_chunks(lid)
    if not chunks:
        return ""
    n = len(chunks)
    df = Counter(t for c in chunks for t in c["tok"])
    idf = {t: math.log(1 + n / df[t]) for t in df}
    q, cur = Counter(tokens(question)), Counter(tokens(current))

    def score(c):
        s = sum(idf.get(t, 0) * min(c["tok"][t], 3) for t in q)
        if s > 0:   # the current lesson part only breaks ties between sections that match the question
            s += 0.3 * sum(idf.get(t, 0) for t in cur if t in c["tok"])
        return s / math.sqrt(1 + len(c["text"]) / 1500)

    scores = [score(c) for c in chunks]
    ranked = sorted(range(n), key=lambda i: -scores[i])
    covered = sum(1 for t in q if t in df) / max(1, len(q))
    if not q or covered < 0.6 or scores[ranked[0]] < 1.0:   # most of the question's words aren't in the guide
        return "(No section of the study guide covers this question.)"
    picked, used = [], 0
    for i in ranked:
        if scores[i] <= 0:
            break
        t = chunks[i]["text"]
        if used + len(t) > GUIDE_BUDGET and picked:
            continue
        picked.append(i)
        used += len(t)
        if used > GUIDE_BUDGET * 0.8 or len(picked) >= 4:
            break
    return "\n\n".join(chunks[i]["text"][:GUIDE_BUDGET] for i in sorted(picked))


# ---------- audio helpers ----------
def audio_ext(data: bytes) -> str:
    if data[:4] == b"RIFF":
        return "wav"
    if data[:4] == b"OggS":
        return "ogg"
    return "mp3"


def audio_duration(path: Path) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def speech_spans(path: Path) -> list:
    """Stretches of speech, found from the pauses between them."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "silencedetect=noise=-38dB:d=0.22",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([0-9.]+)", out)]
    ends = [float(x) for x in re.findall(r"silence_end: ([0-9.]+)", out)]
    dur = audio_duration(path)
    gaps = list(zip(starts, ends + [dur] * (len(starts) - len(ends))))
    spans, t = [], 0.0
    for a, b in gaps:
        if a - t > 0.05:
            spans.append((t, a))
        t = b
    if dur - t > 0.05:
        spans.append((t, dur))
    return spans


def spread(words: list, a: float, b: float) -> list:
    tot = sum(len(w) + 1 for w in words) or 1
    out, t = [], a
    for w in words:
        d = (b - a) * (len(w) + 1) / tot
        out.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
        t += d
    return out


def estimate_words(text: str, path: Path) -> list:
    """No timings from the voice engine: line sentences up with the pauses, then spread words inside each."""
    dur = audio_duration(path)
    spans = speech_spans(path)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    if not spans or len(spans) < len(sentences):
        return spread(text.split(), 0.0, dur)
    # expected end of each sentence (by characters), matched to the nearest pause, in order
    total = sum(len(s) for s in sentences)
    speech = sum(b - a for a, b in spans)
    bounds, k, acc = [], 0, 0
    for s in sentences[:-1]:
        acc += len(s)
        target = acc / total * speech
        best, best_k, run = None, k, 0.0
        for j in range(k, len(spans) - (len(sentences) - len(bounds) - 1)):
            run_j = sum(b - a for a, b in spans[:j + 1])
            if best is None or abs(run_j - target) < best:
                best, best_k = abs(run_j - target), j
        bounds.append(best_k)
        k = best_k + 1
    out, start = [], 0
    for s, end in zip(sentences, bounds + [len(spans) - 1]):
        out += spread(s.split(), spans[start][0], spans[end][1])
        start = end + 1
    return out


def words_from_alignment(al: dict) -> list:
    chars = al.get("characters") or []
    starts = al.get("character_start_times_seconds") or []
    ends = al.get("character_end_times_seconds") or []
    words, cur, s, e = [], "", None, None
    for ch, cs, ce in zip(chars, starts, ends):
        if ch.isspace():
            if cur:
                words.append({"w": cur, "s": s, "e": e})
            cur, s = "", None
            continue
        if s is None:
            s = cs
        cur += ch
        e = ce
    if cur:
        words.append({"w": cur, "s": s, "e": e})
    return words


async def free_memory():
    """Make room on an 8 GB Mac: unload the LLM and ask VoiceStudio to flush caches."""
    async with httpx.AsyncClient(timeout=30) as c:
        for call in (c.post(f"{OLLAMA}/api/generate", json={"model": LLM_MODEL, "keep_alive": 0}),
                     c.post(f"{VOICESTUDIO}/system/flush-memory")):
            try:
                await call
            except Exception:
                pass
    await asyncio.sleep(2)


async def speak_plain(text: str, timeout: float = 600) -> bytes:
    """Cloned voice via VoiceStudio's OpenAI-compatible endpoint (retries once after freeing memory)."""
    for attempt in range(2):
        async with httpx.AsyncClient(timeout=timeout) as c:
            r = await c.post(f"{VOICESTUDIO}/v1/audio/speech", json={
                "model": "omnivoice", "input": text,
                "voice": (await voice_profile())["name"], "response_format": "mp3"})
        if r.status_code == 200:
            return r.content
        if attempt == 0 and "memory" in r.text.lower():
            await free_memory()
            continue
        break
    raise HTTPException(502, f"VoiceStudio speech failed: {r.text[:300]}")


async def speak_with_words(text: str, folder: Path, stem: str) -> dict:
    """Render a clip plus per-word timings for captions."""
    audio, words = None, None
    try:
        async with httpx.AsyncClient(timeout=900) as c:
            r = await c.post(f"{VOICESTUDIO}/elevenlabs/v1/text-to-speech/{(await voice_profile())['id']}/with-timestamps",
                             json={"text": text})
        if r.status_code == 200:
            data = r.json()
            audio = base64.b64decode(data.get("audio_base64", ""))
            al = data.get("alignment") or data.get("normalized_alignment") or {}
            words = words_from_alignment(al) or None
    except Exception:
        audio = None
    if not audio:
        audio = await speak_plain(text)
    path = folder / f"{stem}.{audio_ext(audio)}"
    for old in folder.glob(f"{stem}.*"):
        old.unlink()
    path.write_bytes(audio)
    if not words:
        words = estimate_words(text, path)
    meta = {"audio": path.name, "words": words, "text": text}
    (folder / f"{stem}.json").write_text(json.dumps(meta))
    return meta


def cached(folder: Path, stem: str, text: str):
    f = folder / f"{stem}.json"
    if not f.exists():
        return None
    meta = json.loads(f.read_text())
    return meta if meta.get("text", text) == text else None   # script edited -> needs a re-render


# ---------- routes ----------
@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/check")
async def check():
    status = {"voicestudio": False, "voice": False, "ollama": False, "model": False}
    async with httpx.AsyncClient(timeout=10) as c:
        try:
            status["voicestudio"] = (await c.get(f"{VOICESTUDIO}/health")).status_code == 200
            await voice_profile()
            status["voice"] = True
        except Exception:
            pass
        try:
            tags = (await c.get(f"{OLLAMA}/api/tags")).json()
            status["ollama"] = True
            status["model"] = any(m.get("name", "").startswith(LLM_MODEL) for m in tags.get("models", []))
        except Exception:
            pass
    status["model_name"] = LLM_MODEL
    return status


@app.get("/api/lessons")
def lessons():
    return [{"id": i, "title": load_lesson(i)["title"]} for i in lesson_ids()]


@app.get("/api/lesson")
def lesson(id: str = ""):
    lid = id or lesson_ids()[0]
    L, folder = load_lesson(lid), lesson_cache(lid)
    segs = []
    for i, s in enumerate(L["segments"]):
        meta = cached(folder, f"seg{i}", s["text"])
        segs.append({"title": s["title"], "text": s["text"],
                     "audio": f"/media/{lid}/{meta['audio']}" if meta else None,
                     "words": meta["words"] if meta else []})
    line = L.get("resume_line", "Great question. Okay, let's keep going.")
    resume = cached(folder, "resume", line)
    return {"id": lid, "title": L["title"], "segments": segs,
            "resume_audio": f"/media/{lid}/{resume['audio']}" if resume else None}


@app.post("/api/render/{lid}/{which}")
async def render(lid: str, which: str):
    L, folder = load_lesson(lid), lesson_cache(lid)
    if which == "resume":
        await speak_with_words(L.get("resume_line", "Great question. Okay, let's keep going."), folder, "resume")
    else:
        i = int(which)
        await speak_with_words(L["segments"][i]["text"], folder, f"seg{i}")
    return {"ok": True}


WHISPER_REPO = "mlx-community/whisper-base-mlx"  # small, fast on Apple Silicon


async def transcribe(wav: Path) -> str:
    """Try VoiceStudio's speech-to-text first; fall back to a small local Whisper."""
    try:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f"{VOICESTUDIO}/v1/audio/transcriptions",
                             files={"file": ("q.wav", wav.read_bytes(), "audio/wav")},
                             data={"model": "whisper-1", "language": "en", "response_format": "json"})
        if r.status_code == 200:
            return (r.json().get("text") or "").strip()
    except Exception:
        pass
    try:
        import mlx_whisper
    except ImportError:
        raise HTTPException(500, "No speech-to-text available. In Terminal run: pip install mlx-whisper")
    result = await run_in_threadpool(mlx_whisper.transcribe, str(wav), path_or_hf_repo=WHISPER_REPO)
    try:
        import gc
        import mlx.core as mx
        gc.collect()
        mx.clear_cache()
    except Exception:
        pass
    return (result.get("text") or "").strip()


REFUSAL = "Great question, but that's not in your study guide, so I won't guess. Let's check it together later."
SYSTEM_PROMPT = """You are a warm, encouraging dad helping your middle-school son study botany for Science Olympiad.
Answer using ONLY the study guide sections below.
Rules:
- At most 2 short sentences, in simple words a 12-year-old understands. One everyday analogy is welcome.
- Use the guide's own terms, and keep its facts exact (numbers, names, which is which).
- Speak naturally, like a parent at the kitchen table. No lists, markdown, or emojis.
- If these sections do not contain the answer, reply exactly:
  "{refusal}"

STUDY GUIDE SECTIONS:
{guide}"""


@app.post("/api/ask")
async def ask(audio: UploadFile = File(...), segment: int = Form(0), lesson: str = Form("")):
    lid = lesson or lesson_ids()[0]
    raw = await audio.read()
    with tempfile.TemporaryDirectory() as td:
        src, wav = Path(td) / "in", Path(td) / "q.wav"
        src.write_bytes(raw)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", "-ac", "1", str(wav)],
                       check=True)
        question = await transcribe(wav)

    if not question:
        answer = "Sorry, I didn't catch that. Can you ask me again?"
    else:
        L = load_lesson(lid)
        current = L["segments"][min(segment, len(L["segments"]) - 1)]["text"]
        guide = relevant_guide(lid, question, current)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(guide=guide, refusal=REFUSAL)},
            {"role": "user", "content": f"(We were just covering: {current})\n\nMy question: {question}"},
        ]
        async with httpx.AsyncClient(timeout=180) as c:
            r = await c.post(f"{OLLAMA}/api/chat", json={
                "model": LLM_MODEL, "messages": messages, "stream": False,
                "think": False, "keep_alive": 0,  # unload right after answering, to free RAM for the voice
                "options": {"temperature": 0.2, "num_predict": 160, "num_ctx": 4096}})
        if r.status_code != 200:
            raise HTTPException(502, f"Ollama failed: {r.text[:300]}")
        answer = r.json()["message"]["content"]
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()

    # If the voice is too slow (memory pressure), still show the answer as text and carry on.
    try:
        audio_bytes = await speak_plain(answer, timeout=150)
    except (httpx.TimeoutException, HTTPException) as e:
        print("Voice for answer skipped:", repr(e)[:200])
        return {"question": question, "answer": answer, "audio": None}
    name = f"{uuid.uuid4().hex}.{audio_ext(audio_bytes)}"
    (ANSWERS / name).write_bytes(audio_bytes)
    return {"question": question, "answer": answer, "audio": f"/media/answers/{name}"}
