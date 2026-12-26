# Voxentra: ZentroMart VoiceOps support agent

Voxentra is a staged implementation of the VoiceOps 2026 customer-support agent.
It combines Gemini-based grounded responses, local policy and catalog data,
identity-checked order tools, and Gnani speech recognition and synthesis.

I built it as the capstone for **From Tokens to Transformers**, the free
GenAI x LLM certification course run by the Consulting & Analytics Club at IIT
Guwahati. The capstone brief is the VoiceOps 2026 support-agent task, and the
practice dataset ships with the course (`Capstone_Project_Dataset_FTTT_2026/`).

It runs locally only. The capstone dataset is required for development and is
not included in this repository or in a submission package, and the agent needs
your own Gemini and Gnani API keys. There is no hosted demo.

Public repository: https://github.com/tanishka-td/Voxentra

## Project folders

- `src/zentromart_support/`: application code.
- `demo_inputs/`: two short sample recordings for trying the voice batch runner.
- `Capstone_Project_Dataset_FTTT_2026/`: local practice dataset; excluded from Git and submission.
- `submission/`: report and sample outputs required for the submission; the demo video is still to be added.
- `outputs/`: generated evaluation and voice results; recreated when evaluation commands run and excluded from Git.
- `.cache/`: generated embedding cache; recreated as needed and excluded from Git.

## Setup

1. Install Python 3.10 or newer.
2. Install the project dependencies:

   ```powershell
   python -m pip install -e .
   ```

   If running directly from the source folder in PowerShell, set the import path
   for the current session with `$env:PYTHONPATH = "$PWD\src"`.

3. Create a local environment file and add your `GEMINI_API_KEY`:

   ```powershell
   Copy-Item .env.example .env
   ```

   Add `GNANI_API_KEY` to `.env` to use voice features. Keep both keys private.
4. Extract `Capstone_Project_Dataset_FTTT_2026` into the project folder, or set
   `DATASET_DIR` to its location.

The text model defaults to `gemini-3.5-flash-lite`; embeddings default to
`gemini-embedding-001`. Voice language defaults to `en-IN`. The demo targets
English, Hindi, and Hinglish; a per-file language manifest can mix them in one
batch:

| Language | Gnani STT locale | Gnani TTS language |
| --- | --- | --- |
| English | `en-IN` | `en-IN` |
| Hindi | `hi-IN` | `hi-IN` |
| Hinglish | `en-IN` | `auto` |

The Gnani voice, speech model, and default languages can be set in `.env` or with
the batch command's language options. A language manifest can override the
language per audio file. Hinglish STT uses `en-IN`; for TTS, use
`auto` so the model can handle the mixed-language reply. The installed Gnani
SDK rejects `hi-en` as a TTS language code.

## Run the text agent

Start an interactive prompt-only baseline:

```powershell
python -m zentromart_support.baseline
```

Run it against the 52 practice questions:

```powershell
python -m zentromart_support.baseline --evaluate
```

Try the grounded agent with one question:

```powershell
python -m zentromart_support.chat "How long does a UPI refund take?" --evidence-json
```

The grounded agent retrieves policy evidence and uses deterministic lookups for
supported product, refund, late Express credit, return-window, and pincode
questions. It records the evidence IDs used for each response.

## Evaluate retrieval and answers

Evaluate hybrid retrieval against the evidence labels:

```powershell
python -m zentromart_support.retrieval_eval --top-k 5
```

Use `--lexical-only` to skip embedding API calls and evaluate the BM25 fallback.
Retrieval rankings are written under `outputs/phase2_retrieval/`; cached vectors
are written under `.cache/`.

Generate grounded answers for the practice questions:

```powershell
python -m zentromart_support.question_eval
```

Use `--asr-text` to evaluate the supplied speech-like transcripts. This is text
evaluation; the dataset does not contain audio recordings. Score a formatted JSON result:

```powershell
python -m zentromart_support.score_practice outputs/phase2_rag/step2_rag.json --output outputs/phase2_rag/step2_rag_score.json
```

The local scorer is approximate, not the organizers' official scorer. Practice
answer generation uses Gemini requests and may be interrupted by API quotas; the
runner can resume from valid responses already in the output file. Use
`--overwrite` to regenerate a result after changing the agent. Legacy JSONL input
files are still accepted by the scorer and resume logic.

## Run multi-turn conversations

Start an interactive text conversation:

```powershell
python -m zentromart_support.conversation_cli --output outputs/phase3_conversations/local_turns.json
```

The conversation controller verifies a caller before sharing order facts, allows
general policy questions while verification is pending, and limits verification
to two attempts. Turn logs redact verification numbers.

Evaluate the supplied conversation scenarios:

```powershell
python -m zentromart_support.conversation_eval --lexical-only
```

This writes per-turn decisions, tool calls, evidence IDs, and approximate checks to
`outputs/phase3_conversations/step3_conversations.json`. It can create synthetic handover tickets in
the dataset's tools folder. Use `--limit 1` for a small run, `--overwrite` to
replace an existing report, or repeat `--conversation-id` to select specific
scenarios.

## Process voice messages

Put WAV, MP3, FLAC, OGG, or M4A files in a folder and run:

```powershell
python -m zentromart_support.batch_run path/to/audio_folder --output outputs/phase4_voice/voice_batch
```

By default, each input file starts a separate, single-turn conversation. The
interactive conversation interface accepts text follow-up turns. The batch
runner saves a transcript, reply text, evidence record, and reply audio for each
file. Each JSON record lists `evidence_ids_used` and only the evidence chunks
the agent selected as supporting the reply, along with the speech settings used.
Gnani is the only configured speech provider. A 16 kHz, mono, 16-bit PCM WAV
works without conversion; other input audio requires `ffmpeg` to convert it for
Gnani STT.

To process ordered recordings as voice follow-up turns in one conversation, add
`--single-conversation`. Files are processed alphabetically by filename, so use
names such as `01_question.wav`, `02_followup.wav`, and `03_verification.wav`.
This shares order and verification context only for that batch; separate batch
runs remain separate conversations.

For a folder containing multiple languages, create a JSON manifest keyed by each
audio filename. Per-file values override the command options or `.env` defaults:

```json
{
  "01_english.wav": {"stt_language": "en-IN", "tts_language": "en-IN"},
  "02_hindi.wav": {"stt_language": "hi-IN", "tts_language": "hi-IN"},
  "03_hinglish.wav": {"stt_language": "en-IN", "tts_language": "auto"}
}
```

Pass the manifest with `--language-manifest`:

```powershell
python -m zentromart_support.batch_run path/to/audio_folder --single-conversation --language-manifest path/to/languages.json --output outputs/phase4_voice/mixed
```

For a folder in one language, set the pair on the command:

```powershell
python -m zentromart_support.batch_run path/to/hindi_audio --output outputs/phase4_voice/hindi --stt-language hi-IN --tts-language hi-IN
python -m zentromart_support.batch_run path/to/hinglish_audio --output outputs/phase4_voice/hinglish --stt-language en-IN --tts-language auto
```

Without a manifest entry for a file, the command options or environment defaults
apply. The manifest selects a locale for each file; it does not automatically
detect the spoken language.

## Validate the dataset

From the project folder, run:

```powershell
python Capstone_Project_Dataset_FTTT_2026/validate_dataset.py
```

## Local-only files

`.env`, the dataset, generated `outputs/`, embedding cache, and Python build
metadata are ignored by Git. Keep API keys and personal voice recordings out of
the submission package.
