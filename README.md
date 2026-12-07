# Speaker-Aware Meeting Transcription

Transcribe a meeting WAV locally with multilingual Whisper Tiny. The command returns word times and decoder probabilities as JSON. The development benchmark uses two complete English AMI meetings recorded with mixed headset microphones.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root:

```sh
python -m pip install '.[test]'
meeting-transcript prepare data
meeting-transcript transcribe data/ES2002a.Mix-Headset.wav data/whisper-tiny runs/transcript.json --language en
meeting-transcript evaluate data runs/development
python -m pytest -q
```

The input format is mono 16 kHz, 16-bit PCM WAV. The decoder reads 24-second intervals with up to three seconds of context on each side. It assigns each predicted word to the interval containing its midpoint. Audio memory stays bounded as the file grows. Output storage and the in-memory word list grow with the transcript. The first-result timing measures the first decoded word internally. The CLI writes the final file after decoding.

## Evaluation

The development set is ES2002a and ES2003a. The model receives the mixed audio and the English language hint. Separate scoring code reads the manual word annotations for all four participants per meeting, orders them by start time and breaks ties by participant. Text is case-folded, punctuation is removed and internal apostrophes are retained. Word error rate divides substitutions, deletions and insertions by the number of reference words. Edits are computed separately per recording and pooled by word count. Simultaneous speech can have several valid word orders.

The [recorded CPU run](results/asr-development.json) covered 40.21 minutes and 4,696 reference words. Pooled WER was **39.08%** (679 substitutions, 966 deletions, 190 insertions). Per-meeting WER was 41.36% and 36.16%. Decoding took 41.60 seconds after loading the model. These figures describe the two English development meetings. Other languages, microphones and recording environments require separate evaluation.

## Sources

The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) from the AMI Consortium provides the audio and manual annotations v1.6.2 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This implementation windows the recordings and normalizes and merges participant word labels for scoring. The repository distributes aggregate metrics. The preparation command downloads the licensed inputs from their publishers and verifies their SHA-256 digests.

The multilingual [Whisper Tiny conversion](https://huggingface.co/Systran/faster-whisper-tiny/tree/d90ca5fe260221311c53c58e660288d3deb8d356) by SYSTRAN uses OpenAI Whisper weights under MIT. Decoding uses faster-whisper with CPU int8, four threads and greedy decoding. The probability attached to a word is an uncalibrated decoder score.
