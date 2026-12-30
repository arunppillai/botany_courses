# Raise Hand

A lesson in your own cloned voice that a learner can interrupt. They press the space bar, ask a question out loud, get a short answer grounded in a study guide, and the lesson picks up where it left off.

Everything runs locally on an Apple Silicon Mac. No cloud APIs, no keys.

Built as a weekend project to help my son prepare for Science Olympiad botany. Write-up: [blog post link]

## How it works

**Once, before the lesson:** each part of `lesson.json` is sent to VoiceStudio, which returns audio in your voice plus per-character timings. The app caches both, so playback never waits on a model and words highlight as they're spoken.

**Live, when a hand goes up:**

1. The page pauses the lesson and records the question (MediaRecorder).
2. The app converts it with ffmpeg and transcribes it: VoiceStudio's speech-to-text if it's set up, otherwise a small local Whisper (`mlx-community/whisper-base-mlx`).
3. The app picks the 2–4 sections of `guide.md` that match the question (simple keyword scoring, no vector database) and Ollama answers from only those: two simple sentences, or a polite refusal if the guide doesn't cover it. A real study guide is often 5,000+ words, too much for a small model's context on an 8GB Mac, so it never sends the whole thing. Thinking mode is off, and the model is unloaded right after answering to free memory.
4. VoiceStudio speaks the answer. The lesson resumes at the start of the sentence it paused on.
5. If the voice is too slow (common on 8GB), the answer is shown as text and the lesson carries on.

## Requirements

- Apple Silicon Mac (8GB works with the settings below; 16GB is more comfortable)
- Python 3.12 and ffmpeg (`brew install python@3.12 ffmpeg`)
- [Ollama](https://ollama.com) with a small model: `ollama pull qwen3:1.7b`
- [VoiceStudio](https://github.com/debpalash/VoiceStudio) with a voice profile cloned from your own recording, and its local API running (default `http://127.0.0.1:3900`)

## Setup

```bash
git clone https://github.com/arunppillai/botany_courses.git raise-hand
cd raise-hand
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo '{"voice": "Your profile name"}' > settings.json   # as shown in VoiceStudio
uvicorn app:app --port 8000
```

Open http://localhost:8000 (Safari handles the microphone well). All four status badges should be green. Click **Prepare lesson audio** once, then **Start lesson**. Press the space bar to ask a question, and again when you're done.

## Make it your own

Each lesson is a folder under `lessons/`, and the page has a picker to switch between them:

- `lessons/<name>/lesson.json`: the title, a list of short parts (about a minute each), and the line spoken when resuming. Ending each part with "Any questions so far?" gives natural places to interrupt.
- `lessons/<name>/guide.md`: the study guide. Answers may only use what's in here. Use `#` and `##` headings; the app matches questions to those sections.
- Audio is cached per lesson in `cache/<name>/`. Edit a part's text and only that part is recorded again next time you click Prepare lesson audio. If preparing stops halfway, clicking it again carries on where it stopped.

## Settings

Put these in `settings.json` (`voice`, `model`, `guide_chars`) or set the environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAISE_HAND_VOICE` / `voice` | `MyVoice` | VoiceStudio profile name or id |
| `RAISE_HAND_MODEL` / `model` | `qwen3:1.7b` | Ollama model for answers |
| `guide_chars` | `6000` | How much of the guide goes into each question |
| `VOICESTUDIO_URL` | `http://127.0.0.1:3900` | VoiceStudio API |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama API |

## Notes from an 8GB machine

- Memory, not the chip, is the limit. The voice engine, the answer model and Whisper don't comfortably fit at once, which is why the app unloads the answer model after each reply and falls back to text.
- Close Chrome and other heavy apps while using it.
- If an answer hangs after a memory error, quit VoiceStudio fully (Cmd+Q) and reopen it.

## Responsible use

Only clone a voice you own or have explicit permission to use. The page footer discloses that the voice is cloned.

## License

MIT for this app. VoiceStudio is AGPL-3.0 and its models carry their own licenses; this app only calls VoiceStudio's local API and doesn't include any of its code.
