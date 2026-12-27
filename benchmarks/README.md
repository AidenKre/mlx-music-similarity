# Benchmark

This measures how fast this package is beside other ways of running the same model, Discogs-EffNet. The figures are in the [main README](../README.md#speed). This page says what they mean and how to get your own.

## What is compared

| Name in the results | What it is |
|---|---|
| `mlx` | This package |
| `essentia` | Essentia with TensorFlow, the original implementation of the model |
| `onnxruntime-cpu` | ONNX Runtime on the CPU |
| `onnxruntime-coreml` | ONNX Runtime through Core ML, on the CPU and GPU |

## The three measurements

**The network alone.** All four systems are given the same 640 prepared patches (short slices of spectrogram) in batches of 64. No audio is read. The figure is patches a second.

**One track at a time.** This package and Essentia each take six files from audio file to vector, one call for each file. The six cover every length and format. This package uses one worker. The figure is seconds a track.

**Many tracks at once (bulk).** This package and Essentia each do all 24 files. This package decodes with several workers. Essentia runs several processes that take files from one queue. The figure is tracks a second.

ONNX Runtime is only in the first: the benchmark does not build the steps from audio file to vector around it.

## The audio

By default the benchmark makes its own files with ffmpeg: stereo pink noise, 2, 4 and 6 minutes long, as MP3 and AAC, four of each. With `--tracks FOLDER` it uses your own tracks instead. Their names are not written to the results.

## Checks and tuning before measuring

- **The systems must give the same answers.** For the network, no value may differ from this package's by more than 0.001. For whole files, the vectors of this package and Essentia must have a cosine similarity of at least 0.95. If a check fails, the run stops without results.
- **Each system is tuned.** A short sweep picks the number of threads for Essentia and ONNX Runtime on the CPU, the workers for this package, and the processes and threads for Essentia in bulk. Each system keeps its fastest setting.

Essentia loads audio at its fastest resampling setting. This is in its favour. It also changes its vectors somewhat, and they must still have a cosine similarity of at least 0.9.

## How a figure is reached

- A **round** measures every system once, in a shuffled order, so that a change on the machine does not always fall on the same system.
- After 3 warm-up rounds, **100 rounds** are kept. The number is fixed beforehand and does not depend on the times.
- A system's figure is the **median** of its rounds. "2 times as fast" is the ratio of two medians.
- One system is called **faster** only when the 95% interval of the ratio does not include 1. The interval comes from a bootstrap that redraws the rounds in blocks of 5.

For the network and single tracks, the models stay loaded between rounds. In bulk, every sample is a new process timed from start to end, so starting Python and loading the model are part of the figure.

## What the figures do not show

- They are for one machine and one run.
- When other programs slow several rounds in a row, the intervals are narrower than the truth.
- There is no correction for making several comparisons at once.
- A busy round is not thrown away. The load is recorded, and the summary also gives each ratio over the quieter half of the rounds.
- The noise files are not music, and their lengths suit Essentia's batches slightly.

## Running it

You need the package's weights (see the main README), MTG's ONNX file of the model, their TensorFlow graph for batches of 64, ffmpeg, and Python 3.14, which the locked version of Essentia requires. From the root of the repository:

```
UV_PROJECT_ENVIRONMENT=.venv-tools uv run --python 3.14 --group benchmark \
    python benchmarks/run.py --onnx MODEL.onnx --essentia-graph MODEL.pb --audio AUDIO-FOLDER
```

Leave the machine alone while it runs. `--levels` picks some of `network`, `track` and `bulk`, and `--rounds` changes the number of rounds. A run of fewer than 100 is marked as a trial.

The run writes every sample to a JSON file in `benchmarks/results/` and prints a summary. To print the summary of a file again, with nothing else installed:

```
uv run python benchmarks/run.py --summary RESULTS.json
```
