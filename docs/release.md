# Meeting editor and release evaluation

## Try the editor

Download **minute-demo.zip** from the [v1.0.0 release](https://github.com/Maisha2001/speaker-aware-meeting-transcription/releases/tag/v1.0.0), extract the ZIP and run `python start_demo.py` inside the extracted folder. Open the printed loopback address in your browser. Python 3.11 or newer is sufficient. The demo runs offline.

Click a segment to seek, play the recording, or adjust the speed. Change the text or speaker in the segment editor and save. Search matches the displayed text and speaker names. Export downloads a JSON transcript with the reviewed values, original text, timing and revision. Restoring a segment returns its original values. The demo saves edits in browser storage for the local address. Keep the same port between launches or export to retain a portable copy.

The sample is an authored conversation about preparing a field recorder. Two eSpeak NG voices read it locally. Segment times come from the synthesized audio. You can reproduce the ZIP from the repository root with `python -m pip install espeakng-loader==0.2.4` followed by `python tools/package_demo.py minute-demo.zip`. The scripted captions illustrate the editor. Model accuracy is measured separately on licensed speech.

## Transcribe and correct a WAV

Use Python 3.12 and the local CPU models. Start in a new virtual environment at the repository root.

```sh
python -m pip install '.[service]'
meeting-service prepare data
meeting-service serve data runs/editor
```

Open `http://127.0.0.1:8765/`, choose **New recording**, and supply a mono, 16 kHz, 16-bit PCM WAV, its language and expected speaker count. The demo ZIP includes an example WAV in this format. Save the resulting job URL to reopen the transcript. The editor shows confirmed segments during decoding. Once speaker attribution finishes, corrections are saved to the local job database. An outdated correction is rejected if another edit has already been saved. Reselect the segment to see the latest version. Original word times and model output remain available in the export. New wording has segment-level timing. The editor searches reviewed text, while the service's model search index covers the original hypotheses. [Service API and recovery guide](service.md)

On Windows, closing a browser during a playback request can produce a connection-reset message. The service uses a five-second graceful shutdown timeout. In the installed-wheel check it exited after that timeout with zero running tasks, and the saved edits persisted.

## Final evaluation

The deployed model was fixed before scoring. ES2010a is a complete 10-minute, 44-second AMI recording. Its four speakers have no participant IDs in common with the six AMI meetings used for earlier development, adaptation or model selection. Both conditions use identical words, four known speakers and one English language hint. The noise condition adds deterministic white noise at 10 dB signal-to-noise ratio. The code saves and hashes all predictions before scoring them.

| Metric | Clean | With noise |
| --- | ---: | ---: |
| Word error rate, 1,493 reference words | 33.76% | 65.24% |
| Speaker diarization error, 0.25 s collar | 43.30% | 48.84% |
| Speaker diarization error during overlap, same collar | 68.72% | 70.16% |
| Median word-start error on lexically matched tokens | 80 ms | 110 ms |
| Word error within 1 s of internal chunk boundaries | 39.02% | 74.80% |
| Time to first decoded word, models loaded | 0.44 s | 0.32 s |
| ASR time divided by recording duration | 0.018 | 0.017 |

Clean decoding took 11.36 seconds on a four-thread CPU, followed by 14.71 seconds for speaker attribution and alignment. The first-word measurement excludes model loading, upload, indexing and speaker attribution. The separate [service timing run](../results/service.json) measures upload through completion with a cancellation and process restart. Boundary WER independently assigns each word by midpoint to the one-second regions around internal 24-second edges. Its denominator is 123 reference words. Full WER includes lexical errors that matched-token timing cannot measure. The clean system assigned the correct speaker to 792 of 1,044 exactly matched words, assigned the wrong speaker to 246 and left six unassigned. [Full aggregate results](../results/final-evaluation.json)

**Decoder confidence.** On clean speech, 847 of 941 emitted tokens with decoder probability at least 0.80 matched the reference, compared with 85 of 157 below 0.50. These are descriptive bins of the frozen output. Deleted reference words have no decoder score. The probabilities are uncalibrated.

**Language changes.** Twelve constructed pairs join a French and a Spanish FLEURS utterance with a quarter-second pause. Six pairs start in each language. Each language uses twelve distinct prompts beyond the 64 ranked prompts used in the earlier adaptation comparison. With only the first language supplied to the decoder, whole-pair WER was 77.72% across 615 reference words. First-side WER was 58.57%, rising to 95.22% after the switch. Side scores assign each hypothesis word by midpoint. Whole-pair scoring allows edits across that boundary. These pairs test a controlled change in language and speaker. Natural code-switching, within-speaker switches, other languages and overlapping multilingual meetings need separate evaluation.

The meeting score describes one English recording. Overlap remains difficult for the mono speaker model, and additive white noise represents one distortion. Model selection and this evaluation used the original Whisper Tiny default. The distributed experimental adapter and its clean/noisy multilingual comparisons are documented in the [adaptation study](adaptation.md).

## Reproduce the scores

Run the following from a source checkout in a separate environment. Preparation downloads the pinned public data and models and verifies file digests. Prediction and scoring run locally. Use a new output directory. Prediction writes licensed audio derivatives and word-level outputs there. The release publishes aggregate measurements.

```sh
python -m pip install '.[adapt,service]'
python tools/evaluate_release.py prepare data runs/evaluation
python tools/evaluate_release.py predict data runs/evaluation
python tools/evaluate_release.py score data runs/evaluation
python tools/evaluate_release.py confidence data runs/evaluation
```

The AMI Consortium supplies the recording and manual annotations under CC BY 4.0. Google's FLEURS supplies the French and Spanish validation recordings and transcripts under CC BY 4.0. This evaluation adds noise, joins selected utterances and scores normalized transcripts. The public scorecard excludes meeting audio and word-level predictions. [AMI](https://groups.inf.ed.ac.uk/ami/download/) · [Pinned FLEURS release](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)

To record the five aggregate reports in a private local MLflow experiment, install `mlflow-skinny==3.4.0` and run `python tools/track_results.py runs/mlruns`. The command prints the run ID and verifies that the stored metrics match the reports.
