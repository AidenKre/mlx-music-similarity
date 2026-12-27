# How the port was checked

This package runs Discogs-EffNet on MLX. The network, the spectrogram in front of it and the step that combines the results were written from scratch, so each had to be checked against the original.

The check is the script `verify_port.py` in this folder. This page says what it compares and what it found.

## The short answer

Given the same audio samples, this package and the original give the same vector, apart from the rounding of 32-bit numbers. Given the same audio *file*, the vectors are close but not equal, because the two resample the audio differently.

## What it is compared against

| Reference | What it is used to check |
|---|---|
| MTG's ONNX file, run by ONNX Runtime on the CPU | The converted weights and the network |
| [Essentia](https://essentia.upf.edu/), with MTG's TensorFlow graph | The spectrogram, the decoding and the finished vectors |

MTG, the Music Technology Group at Universitat Pompeu Fabra, made the model and Essentia.

## How a track becomes a vector

1. **Decode:** ffmpeg turns the file into mono audio at 16 kHz.
2. **Spectrogram:** the audio becomes a picture of how loud each of 96 frequency bands is over time.
3. **Patches:** the picture is cut into overlapping pieces of 128 frames, about two seconds each.
4. **Network:** each patch becomes 1280 numbers.
5. **Combine:** the mean over all patches is the track's vector.

The script checks the steps one at a time, so that a difference can be traced to its step, and then all of them together.

## What was checked, and the results

These results are from a run on 26 December 2026 on an Apple M4 Pro, at commit `539f3e2`, with MLX 0.33.0 and ffmpeg 9.1, on 25 audio files. All 14 checks that have a limit passed.

Errors are relative: the size of the difference divided by the size of the reference. Cosine distance is 0 for two vectors that point the same way.

| Check | Result | Limit |
|---|---|---|
| **Weights.** Every array in the converted file equals one in the ONNX file, bit for bit | 162 of 162 | all |
| **Network, part by part.** Each block is given the reference's input, and its output compared | at most 6.1e-07 | 1e-05 |
| **Network, whole.** From patches to the 1280 numbers | 2.1e-06 | 1e-04 |
| **Spectrogram**, from the same samples | 3.5e-06 | 3e-05 |
| **Number of patches** per file | same for all 25 | same |
| **Vectors from the same samples**, cosine distance | at most 5.0e-10 | 1e-08 |
| **Decoding**, samples of one file, worst case (noise) | 0.15 | 0.25 |
| **Decoding**, typical error of a group of files | at most 0.017 | 0.1 |
| **Decoding**, files shifted in time or of another length | none | none |
| **Vectors from the same file**, cosine distance | typically 0.001, at most 0.023 | 0.05 |
| **Nearest other recording** is the same in both | all 25 files | all |
| **Combining rules** (mean, max, median) against NumPy | at most 1.7e-07 | 1e-05 |
| **Batching:** a patch gives the same result among other tracks' patches | at most 1.1e-06 | 1e-05 |
| **Two runs** give the same vectors | identical | 1e-05 |

The two network checks do not use the two left-over arrays of the ONNX file, which give style labels. This package stops at the vector.

## Why vectors from the same file differ

The two bring the audio to 16 kHz by different methods: this package uses ffmpeg, and Essentia has its own. The samples differ slightly, mostly in the highest frequencies, and the vectors follow.

For scale:

- Essentia's loader has its own quality setting. Its vectors at two settings of it were further apart (typically 0.035) than this package's are from Essentia's default (typically 0.001).
- The nearest *file* was not always the same: it differed for 4 of the 25. The test set holds the same recording saved in several forms, which are very close to each other, so small differences change their order. The nearest *other recording* was the same for all 25.

## What this does not show

- The test set is small: 10 sources. It shows that the port is not wrong, not how often the neighbours would differ in a large library.
- `analyze` itself is not called, because it accepts only the published weights file. The script calls the code `analyze` uses to run many tracks.
- The tight limit on vectors is measured one track at a time. The vectors of the many-track run are held to the looser 0.05, and to the batching and two-run checks.
- The limits sit above what was measured on one machine. Another Mac or MLX version may give slightly different numbers.

## The audio

Six recordings from Wikimedia Commons, the first 90 seconds of each, saved as MP3 and FLAC, mono and stereo, at 44.1 and 48 kHz (18 files):

| Recording | By | Licence as Commons states it |
|---|---|---|
| Brahms, Symphony No. 4, III | Musopen Symphony Orchestra | CC0 |
| Chopin, Nocturne Op. 37 No. 2 | Olga Gurevich | CC0 |
| Gesù Bambino | Chorus of the U.S. Army Band | Public domain |
| Big band swing | Audionautix | CC BY 3.0 |
| Synth pop | Mesostic | CC0 |
| "Krakatoa" | VX | CC BY-SA 3.0 |

The other files are made with ffmpeg: a tone, a sweep and noise (4 files), and three short files that test how the end of a track is cut. No audio is stored in this repository.

## Running it

You need Python 3.14, ffmpeg, the converted weights file, MTG's ONNX file and TensorFlow graph, and some audio files of your own. MTG's files are on the [Essentia models page](https://essentia.upf.edu/models.html), and the converted weights and the script that converts them are in [mlx-discogs-effnet](https://github.com/AidenKre/mlx-discogs-effnet). From the root of the repository:

```
UV_PROJECT_ENVIRONMENT=.venv-tools uv run --python 3.14 --group verify \
    python tools/discogs_effnet/verify_port.py \
    --weights WEIGHTS.safetensors --onnx MODEL.onnx --original MODEL.pb AUDIO [AUDIO ...]
```

It prints a full report, with every number above and the ones behind them, and saves a copy. It exits with 0 if every check passes and 3 if one fails.

## The everyday tests

`uv run pytest` is separate from all of this. It needs neither the weights nor the other programs, and checks that each part of the package behaves as intended. It cannot tell whether the model's output is right: that is what this script is for.
