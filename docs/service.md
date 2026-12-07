# Local transcription service

The service accepts a mono, 16 kHz, 16-bit PCM WAV of up to one hour. It transcribes one recording at a time on the CPU. A client can read and search the transcript as it arrives, disconnect, and return to the same job later. After the last window, WeSpeaker assigns anonymous speaker labels across the recording.

## Start a server

Use Python 3.12 on a machine with an AVX2-capable x86 CPU. The state directory must support hard links, SQLite WAL and file locks. Keep it on a local drive. The server stores audio, text and embeddings there. It runs as a single-user process on loopback.

```sh
python -m pip install '.[service]'
meeting-service prepare data
meeting-service serve data runs/service --port 8765
```

The first command below downloads the licensed AMI development inputs for the example. The second sends the WAV body to the running server. On Windows PowerShell use `curl.exe` for the upload.

```sh
meeting-transcript prepare data
curl -H "Content-Type: audio/wav" --data-binary "@data/ES2002a.Mix-Headset.wav" "http://127.0.0.1:8765/jobs?language=en&speakers=4"
```

The response includes the job `id`, `state` and `next_window`. Use a Whisper language code and the expected speaker count (1–16). The service uses the original Whisper Tiny checkpoint selected in the adaptation study. Each recording receives one language hint. Mono attribution selects at most one primary speaker at a time.

## Read, search and resume

Replace `{id}` with the returned job ID. Paths below are relative to `http://127.0.0.1:8765`.

| Request | Response |
| --- | --- |
| `GET /jobs/{id}` | State, processing generation, next 24-second window and any failure. |
| `GET /jobs/{id}/segments?after=0&limit=50` | Timed segments and their words. Pass the last segment ID as the next cursor. Fetch again after completion for final labels. |
| `GET /jobs/{id}/search?q=remote%20control&mode=literal` | Token-phrase matches in this job, ranked by SQLite FTS5. |
| `GET /jobs/{id}/search?q=television&mode=semantic` | Segments ranked by cosine similarity to a multilingual sentence embedding. The exact scan grows linearly with the job's segment count. |
| `GET /jobs/{id}/audio` | Original WAV, including byte-range support for playback. |
| `POST /jobs/{id}/cancel` | Stops further checkpoints for this attempt and retains confirmed windows. |
| `POST /jobs/{id}/resume` | Queues a cancelled or failed job from its last confirmed window. |

Connect to `ws://127.0.0.1:8765/jobs/{id}/events?after=0` for incremental updates. Each event carries a sequence number. Save the last number processed and pass it as `after` to reconnect. A `window` event includes new segment IDs, text and times in seconds. Silent windows can have an empty segment list. The `completed` event signals that speaker labels are available in the segment endpoint. A terminal stream closes after replay.

Each confirmed window stores its text, embeddings, next cursor and event in one transaction. Resubmitting the same bytes, language, speaker count and pipeline returns the same job. Cancellation takes effect in storage immediately. An inference already running can finish, but its stale result is discarded. After a process interruption, restart the server with the same model and state directories. It may decode the interrupted window again. If interrupted during global speaker attribution, that stage restarts from the beginning. Audio and transcripts remain on disk until the operator removes the state. An interrupted upload can leave a temporary file.

## Reproduce the recovery check

```sh
meeting-transcript prepare data
meeting-service prepare data
python tools/verify_service.py data runs/service-verification
```

Use a new output directory. The script starts its own loopback server, uploads ES2002a, cancels and resumes the job, forcibly stops that server process during decoding, and starts a new one against the same database. It checks window order, stable segment IDs, event replay, timed words, final speaker labels and range playback. It scores the recovered transcript against AMI's manual words and issues four search queries. Audio, events and full transcripts stay in the local output directory.

In the [recorded run](../results/service.json), the 21-minute, 13-second meeting produced 54 windows, 180 segments and 2,194 timed words. The service resumed at windows 3 and 7, counting from zero. The recovered words, timestamps, decoder scores and speaker labels matched the uninterrupted development output. Word error rate was 41.36% against 2,633 reference words. The first text arrived 0.66 seconds after upload began. Completion took 43.69 seconds including cancellation and restart, with initial model loading measured separately. These timings come from one Windows CPU run.

The phrase “remote control” appeared in the first result for the literal query and for the English, French and Spanish semantic examples. These four queries cover one topic in one English meeting. The search check measures retrieval of that phrase and provides no estimate of relevance across topics or languages.
