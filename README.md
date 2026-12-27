<div align="center">

# mlx-music-similarity

**Find the tracks in your music library that sound alike, on your own Mac.**

![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-only-black?logo=apple)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)
![Built on MLX](https://img.shields.io/badge/built_on-MLX-orange)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

[Quick start](#quick-start) · [Speed](#speed) · [Goals](#goals) · [Limits](#limits) · [How it was checked](tools/discogs_effnet/README.md) · [Model weights](https://github.com/AidenKre/mlx-discogs-effnet)

</div>

This is an early version and is not on PyPI. The model it uses is licensed for [non-commercial use only](#the-model-weights).

Each track is decoded with ffmpeg and turned into a vector of 1280 numbers by the Discogs-EffNet model, which runs on [MLX](https://github.com/ml-explore/mlx). Two tracks count as alike when their vectors are close. The work is done on your own machine, and a library is saved with its vectors as one file.

```python
from pathlib import Path

import mlx_music_similarity as mms

lib = mms.Library()
lib.add_tracks(Path("music").rglob("*.flac"))
lib.analyze()

for match in lib.similar("music/piano.flac", k=3):
    print(f"{match.score:.3f}  {match.key}")
```

```
0.621  music/choir.flac
0.594  music/orchestral.flac
0.383  music/jazz.flac
```

<sub>Real output for six [openly licensed recordings](tools/discogs_effnet/README.md#the-audio): piano, choir, orchestra, jazz, synth pop and metal.</sub>

## Goals

| Goal | Where it stands |
|---|---|
| **Fast** | 2.5 times as fast as Essentia on one track, 3.3 times on 24. ONNX Runtime through Core ML still runs the network alone 1.9 times as fast as this package. |
| **Several analysis methods** | One so far, Discogs-EffNet. A library records which method made its vectors. |
| **Full use of MLX and unified memory** | The spectrogram and network run on the GPU through MLX. Tuning has only started. |

```mermaid
flowchart LR
    subgraph CPU
        F[Audio file] --> D[ffmpeg decodes<br>and resamples]
    end
    subgraph GPU["GPU, through MLX"]
        S[Spectrogram] --> N[Discogs-EffNet] --> M[Mean over patches]
    end
    D --> S
    M --> V[Vector of<br>1280 numbers]
```

## Speed

On a single track, this package is 2.5 times as fast as [Essentia](https://essentia.upf.edu/), the usual way to run this model, and on 24 tracks at once 3.3 times as fast.

<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/speed-2026-12-26-dark.svg">
<img src="docs/speed-2026-12-26-light.svg" width="720" alt="Speed chart. One track: 0.32 s against 0.79 s for Essentia. 24 tracks: 8.1 tracks a second against 2.5. Network alone, patches a second: ONNX Runtime with Core ML 5,483, this package 2,963, ONNX Runtime on the CPU 1,088, Essentia 805.">
</picture>
</p>

Measured on 26 December 2026 on one machine, an Apple M4 Pro (Mac16,8) with 24 GB of memory, with MLX 0.33.0 and the benchmark in [`benchmarks/`](benchmarks). Another Mac, or other audio, will give other figures. The network was measured on a quiet machine. The other two were measured while another program kept about 3 of the 12 cores busy; over the quieter half of those rounds the ratios were 2.4 and 3.3.

The audio is generated noise: MP3 and AAC files of 2, 4 and 6 minutes. A patch is a piece of spectrogram about two seconds long, which is what the network reads. ONNX Runtime is compared on the network only.

Each figure is the median of 100 rounds in which the systems take turns in a shuffled order, and every sample is in [`2026-12-26-mac16-8.json`](benchmarks/results/2026-12-26-mac16-8.json). [The benchmark's README](benchmarks/README.md) says what is measured, what the figures do not show and how to run it.

## Getting started

You need:

- A Mac with Apple Silicon.
- Python 3.12 or later.
- [ffmpeg](https://ffmpeg.org/) on the `PATH`. With Homebrew:

```sh
brew install ffmpeg
```

The only Python dependency is MLX.

### Install

Install from this repository. With uv, in a new project:

```sh
uv init my-music
cd my-music
uv add git+https://github.com/AidenKre/mlx-music-similarity@v0.1.0
```

Or with pip:

```sh
pip install git+https://github.com/AidenKre/mlx-music-similarity@v0.1.0
```

### The model weights

The weights are not part of the package. Fetch them once per machine, from the shell:

```sh
uv run mlx-music-similarity download discogs-effnet
```

Without uv, leave out `uv run`. Or from Python:

```python
import mlx_music_similarity as mms

mms.download("discogs-effnet")
```

The shell command shows the licence notice and asks before fetching (`--yes` skips the question). The Python call prints the notice and fetches without asking. Nothing else in the package uses the network.

The model is Discogs-EffNet, by the Music Technology Group, Universitat Pompeu Fabra. Its weights are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with credit, and the same licence on anything derived from them. That is not the licence of this package. The file that is fetched holds the weights converted for MLX. It and the script that made it are at <https://github.com/AidenKre/mlx-discogs-effnet>.

The file is kept under `~/Library/Caches/mlx-music-similarity/`. Set the environment variable `MLX_MUSIC_SIMILARITY_CACHE` to keep it in another folder. Only `analyze` needs the weights: a saved library can be loaded and searched without them.

<details>
<summary>The download fails with <code>CERTIFICATE_VERIFY_FAILED</code></summary>

If the download fails because the server's certificate cannot be checked (`CERTIFICATE_VERIFY_FAILED`), your Python has no certificates to check it with. That is so for Python installed from python.org on macOS until you run `Install Certificates.command` once, from its folder in Applications.

</details>

### Quick start

```python
from pathlib import Path

import mlx_music_similarity as mms

lib = mms.Library()
# Every MP3 and FLAC file under a folder. A list of paths works too.
kinds = {".mp3", ".flac"}
lib.add_tracks(p for p in Path("music").rglob("*") if p.suffix.lower() in kinds)

# Analyse the tracks that don't have a vector yet.
# workers is how many tracks are decoded at once.
report = lib.analyze(workers=4)
print(f"analysed {len(report.analyzed)}, failed {len(report.failed)}")
for key, error in report.failed.items():
    print(f"  {key}: {error!r}")

# The tracks most like one track, the closest first.
for match in lib.similar("music/piano.flac", k=3):
    print(f"{match.score:.3f}  {match.key}")

# One file holds the tracks and their vectors.
lib.save("library.mms")
lib = mms.Library.load("library.mms")
print(f"{len(lib)} tracks, {len(lib.pending())} still to analyse")
```

Output for the same six recordings:

```
analysed 6, failed 0
0.621  music/choir.flac
0.594  music/orchestral.flac
0.383  music/jazz.flac
6 tracks, 0 still to analyse
```

- The key of a track is its path, as you wrote it. To use keys of your own, give `add_tracks` a mapping from key to path.
- `analyze` does not raise for a track that it cannot analyse. The track is in `report.failed` with its error, and it stays pending, so the next `analyze` tries it again.
- `workers` defaults to 4, which was enough to keep the network busy on the development machine.
- The score is the cosine similarity of the two vectors: 1 is the closest.
- A long `analyze` can use much of the machine's memory. See [Limits](#limits).

There is more, such as removing a track and pointing a track at a file that has moved. Every public name has a docstring, so `help(mms.Library)` is the place to look.

## Limits

- **Loudness is not normalised.** The same recording at another volume gets another vector. If the levels in your library are very uneven, normalise the files before you analyse them.
- **Short and silent tracks fail.** A track needs a little over two seconds of audio, and at least one sample that reaches −80 dBFS. A track without them is in `report.failed` with an `AnalysisError`.
- **The vectors are not Essentia's.** They're close to the original implementation's, but don't mix the two in one library or expect exactly the same neighbours. [How the port was checked](tools/discogs_effnet/README.md).
- **Vectors are not always the same bit for bit.** Two runs on the same file agree to about one part in a million.
- **Memory.** A long `analyze` can use much of the machine's memory, and releases it when it ends. With 600 tracks on a 24 GB Mac it reached 18 GB. A cap of 4 GB on MLX's cache held it under 6 GB, at little or no cost in speed:

  ```python
  import mlx.core as mx

  mx.set_cache_limit(4 * 1024**3)  # before analyze
  ```

## Method versions

The method version goes up when a release changes the vectors it produces. Vectors from two versions cannot be compared, so a new version means analysing the library again.

A library that was saved with an older version still loads, and it can be searched and saved as it is. But `analyze` adds nothing to it: when there is a track to analyse, it raises `MethodMismatchError`. `lib.analyze(force=True)` discards the old vectors and analyses every track again, from its audio file, with the version the package has.

## Changes

See [CHANGELOG.md](CHANGELOG.md).

## Licence

The package is under the MIT licence: see [LICENSE](LICENSE). The [model weights](#the-model-weights) have their own, non-commercial licence.
