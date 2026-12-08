# Speaker-Aware Meeting Transcription

Transcribe a meeting WAV locally with multilingual Whisper Tiny. The command returns word times and decoder probabilities as JSON. The development benchmark uses two complete English AMI meetings recorded with mixed headset microphones.

## Try the editor

[Download the playback and correction demo](https://github.com/Maisha2001/speaker-aware-meeting-transcription/releases/download/v1.0.0/minute-demo.zip). Extract it, run `python start_demo.py` and open the printed address. The offline sample uses two synthesized voices. Select a segment to seek, correct its wording or speaker, and export the reviewed transcript. The live service also accepts recordings and saves edits across restarts.

On the final 10-minute English AMI meeting, word error was **33.76%** on clean speech and **65.24%** with 10 dB white noise. Speaker diarization error during overlapping speech was **68.72%** on the clean mix with a 0.25-second collar. [Setup, release evaluation and limitations](docs/release.md)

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

## Speaker attribution

For a mixed recording, supply the number of participants. WeSpeaker embeds up to two seconds of speech around each one-second interval detected by Silero VAD. Average-linkage clustering uses cosine distance to group intervals across the meeting. Labels such as S1 are local to that recording. This mode assigns at most one speaker at a time and uses quadratic clustering memory in the number of intervals.

With separate, synchronized headset tracks, the second mode combines per-track speech detection with 20 ms energy measurements. It keeps tracks above −52 dBFS and within 12 dB of the loudest track. Several microphones can be active at once. The word timeline retains all intersecting labels, marks simultaneous speech and leaves the primary label blank in silence or a duration tie. Crosstalk, unequal gain and short interruptions can cause errors. Recordings must share the same time origin.

```sh
meeting-speakers prepare data
meeting-speakers attribute data/ES2002a.Mix-Headset.wav runs/development/ES2002a.json runs/speakers.json --model data/voxceleb_resnet34_LM.onnx --speakers 4
meeting-speakers evaluate data runs/development runs/speaker-evaluation
```

To attribute a custom transcript using separate microphones, replace the model arguments with `--headsets mic1.wav mic2.wav`. Supply one track per participant and a transcript produced from the corresponding mixed recording.

### Development results

| Input and method | Speaker error, no collar | Speaker error, ±0.25 s | During overlap, ±0.25 s |
| --- | ---: | ---: | ---: |
| Mix, one speaker for all detected speech | 66.67% | 65.60% | 63.80% |
| Mix, clustered embeddings, four known speakers | 40.70% | 35.27% | 60.34% |
| Four headsets, independent activity | 52.96% | 48.40% | 62.56% |

Diarization error rate (DER) adds missed, false-alarm and confused speaker time and divides by reference speaker time. The benchmark scores the full recording against the AMI manual segment boundaries. It merges touching turns by participant, omits the specified margin on either side of each reference boundary and counts each simultaneous speaker separately. Anonymous labels are matched to references once per recording and collar, using maximum total agreement. The overlap slice retains that same mapping. Rates pool speaker time across both meetings. The headset system has access to four separate inputs. [Full development measurements](results/diarization-development.json)

Of 4,696 reference tokens, 3,051 matched a decoded word in the edit alignment. On those matches the mono system assigned 2,816 correct speakers, 202 incorrect speakers and left 33 unassigned. Across the two meetings the median absolute word-start error was 90 ms in each, with 90th percentiles of 240 and 220 ms. These timing and word-attribution numbers exclude lexical errors. The full WER and DER include missed speech.

## Meeting adaptation

A 49,152-parameter update to Whisper Tiny was trained on two separate English meetings and tested on 316 held-out clips across three languages. The original model remains the default. On clean English meeting clips its word error rate was 37.78%, compared with 41.50% for the adapter. The experimental weights, training instructions and clean/noisy results are available in the [adaptation study](docs/adaptation.md).

## Resumable transcription service

Upload a WAV to stream timed segments and search confirmed text while processing continues. On a 21-minute AMI meeting, cancelling and then restarting the server recovered all 2,194 timed words and their speaker labels. The first text arrived in 0.66 seconds. See the [local service guide](docs/service.md) for setup, API examples and recovery measurements.

## Sources

The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) from the AMI Consortium provides the audio and manual annotations v1.6.2 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This implementation windows the recordings and normalizes and merges participant word labels for scoring. The repository distributes aggregate metrics. The preparation command downloads the licensed inputs from their publishers and verifies their SHA-256 digests.

The multilingual [Whisper Tiny conversion](https://huggingface.co/Systran/faster-whisper-tiny/tree/d90ca5fe260221311c53c58e660288d3deb8d356) by SYSTRAN uses OpenAI Whisper weights under MIT. Decoding uses faster-whisper with CPU int8, four threads and greedy decoding. The probability attached to a word is an uncalibrated decoder score.

The [WeSpeaker ResNet34-LM model](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e) by the WeSpeaker team provides VoxCeleb-trained embeddings under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This application runs the original ONNX weights locally with 80-bin mean-centered filterbanks. Speech detection uses the Silero model included in faster-whisper 1.2.1.

Semantic segment search uses the Sentence Transformers [multilingual MiniLM model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) under Apache 2.0. The service uses the pinned AVX2 quantized ONNX weights, masked mean pooling and normalized cosine similarity.
