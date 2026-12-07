# Meeting speech adaptation

The adapter trains 49,152 parameters in the query and value projections of Whisper Tiny’s decoder cross-attention. The other 37,760,640 parameters are frozen. Training uses two English AMI headset-mix recordings, ES2005a and ES2006a. The 129 non-overlapping 12-second clips with at least two reference words contain 25.8 minutes of audio. Word midpoints determine clip membership. The loss covers text and the end token after the language and task prefix.

Rank is 8 and alpha is 16. AdamW uses a learning rate of 0.0003 and batch size four for three epochs. Training writes a SafeTensors checkpoint after each epoch. The third was selected in advance. On an RTX 5070, the recorded training pass, including local model loading and feature preparation, took 3.82 seconds. Peak PyTorch GPU allocation was 518,468,608 bytes. These measurements exclude downloads, conversion, scoring and other processes. The [training and comparison report](../results/adaptation.json) includes the digest of the distributed checkpoint.

## Reproduce

Use a separate Python 3.12 environment. The commands below run on CPU by default. For GPU training, install a matching PyTorch 2.11.0 CUDA build and append `--device cuda` to the train command.

```sh
python -m pip install '.[adapt,test]'
meeting-adapt prepare data
meeting-adapt train data runs/fit
meeting-adapt export data runs/base
meeting-adapt export data runs/adapted --adapter checkpoints/meeting-r8.safetensors
meeting-adapt compare data runs/base runs/adapted runs/comparison
meeting-transcript transcribe example.wav runs/adapted runs/transcript.json --language en
```

The example exports the distributed checkpoint. To use your training run, replace its path with `runs/fit/epoch-3.safetensors`. Choose new output directories for each run. Exact CUDA retraining can vary across hardware and library builds. The model export works locally, merges the low-rank update and produces the same CTranslate2 input format as the baseline.

## Evaluation

English evaluation uses all consecutive windows from ES2007a and ES2008a, including silence and overlap. The two training meetings and two evaluation meetings have eight participants each with no shared IDs. Two lexical annotations at the end of ES2008a lack word times. They are scored at the preceding same-speaker boundary. French and Latin American Spanish each contribute 64 distinct FLEURS validation prompts. A stable filename hash selects one recording per prompt before decoding or reading its transcript.

Each model receives the same audio, known language and greedy CPU int8 decoder. Each recording is evaluated clean and with deterministic additive white noise at 10 dB signal-to-noise ratio. Clean and noisy variants share a reference. WER pools insertions, deletions and substitutions within each language and condition and divides by the reference word count. The protocol accepts an adapted default only if both English conditions improve and no other language-condition WER rises by more than two percentage points.

| Language and input | Clips | Reference words | Base WER | Adapted WER |
| --- | ---: | ---: | ---: | ---: |
| English meeting, clean | 188 | 5,145 | 37.78% | 41.50% |
| English meeting, 10 dB | 188 | 5,145 | 85.03% | 116.81% |
| French read speech, clean | 64 | 1,477 | 60.87% | 55.38% |
| French read speech, 10 dB | 64 | 1,477 | 125.80% | 139.27% |
| Spanish read speech, clean | 64 | 1,633 | 30.43% | 29.09% |
| Spanish read speech, 10 dB | 64 | 1,633 | 49.97% | 51.99% |

The base model remains the default. Adaptation improved clean French and Spanish but worsened both English conditions and every noisy condition. Insertions can take WER above 100%. Both JSONL prediction logs were independently rescored across 632 paired clip conditions.

This is a single-seed development comparison. FLEURS contains read speech. Its validation data measures cross-language transfer and does not establish multilingual meeting or code-switching accuracy. White noise tests one controlled distortion. The 12-second scoring protocol differs from continuous full-meeting transcription.

## Sources

The AMI Consortium provides the English signals and annotations under CC BY 4.0. Google’s FLEURS benchmark provides French and Spanish validation recordings and transcripts under CC BY 4.0. This experiment segments AMI, normalizes reference text, selects FLEURS recordings and generates the paired noise condition locally. [AMI downloads](https://groups.inf.ed.ac.uk/ami/download/) · [Pinned FLEURS dataset](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)

The SafeTensors file contains decoder updates trained by Maisha2001 for this experiment. Export requires the original Whisper Tiny model from OpenAI’s Hugging Face release, whose model card lists Apache 2.0. The adapter is distributed under Apache 2.0. [Pinned base model](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) · [Adapter license](../checkpoints/LICENSE.txt)
