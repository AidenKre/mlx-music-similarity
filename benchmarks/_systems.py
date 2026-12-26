"""The systems the benchmark compares.

At the level of the network alone every system is handed the same patches, as NumPy arrays
of one batch each, and gives back the embeddings of each batch as a NumPy array. The systems
are this package, Essentia, ONNX Runtime on the CPU and ONNX Runtime through Core ML. Before
anything is timed they are held against each other on one batch: systems that do not give
the same embeddings are not worth comparing for speed.

At the other two levels a system is handed audio files and does everything itself, from
decoding a file to the vector of the track. Only this package and Essentia can. One track at
a time, both are in the process of the benchmark, each file is a call of its own, and the
two are first held against each other by the cosine between their vectors of every file.
That is done with Essentia's loader as it is by default, and once more with the faster
setting of it that is timed, which moves Essentia's own vectors by an amount that depends on
the audio. In bulk a system gets all the files at once and spreads the work as it can: this
package over the threads that decode, Essentia over processes. A pass is then a process of
its own, started anew every time, and the pass is all of that process, its start and the
loading of its model included. What starts a process is passed in, so that can be tested
without a child.

NumPy, Essentia and ONNX Runtime are only in the environment the benchmark is run in. They
are loaded inside the functions that need them, so the rest of this file can be used, and
tested, where they are not installed.
"""

import importlib
import math
import multiprocessing
import os
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

from benchmarks._audio import AudioFile
from benchmarks._stats import median
from benchmarks._timing import Sample, measure

# How many patches every system is given in one call. The graph Essentia loads takes no
# other number, and this package computes its own batches at this size too.
BATCH_SIZE = 64

# How many values the network gives for a patch.
EMBEDDING_SIZE = 1280

# The most that any value of a system's embeddings may differ from this package's before
# the benchmark refuses to compare them. Systems that run the same network in float32 were
# seen to differ by a few millionths, and a wrong network differs by far more than this.
AGREEMENT_LIMIT = 1e-3

# The least the cosine between this package's vector of a track and Essentia's may be before
# the benchmark refuses to compare the two, with Essentia's loader as it is by default. They
# do not start from the same samples: each brings the audio to 16 kHz in its own way, so
# their vectors are close and not the same. On 22 real tracks the cosine was 0.983 or more.
COSINE_LIMIT = 0.95

# The least that cosine may be with the setting of Essentia's loader that is timed. That
# setting resamples in another way, which moves Essentia's own vectors by an amount that
# depends on the audio: on generated noise the cosine was about 0.994 (higher than with the
# default setting, 0.969), and on some real tracks it was 0.945 to 0.954 (lower than with the
# default, 0.997 or more). So this limit only catches what is plainly wrong: another model or
# another file gave 0.3 to 0.6.
TIMED_COSINE_LIMIT = 0.9

# What the two systems that take audio files are called in the samples and in a report.
PACKAGE = "mlx"
ESSENTIA = "essentia"

# What ONNX Runtime on the CPU is called in the samples and in a report.
ONNXRUNTIME_CPU = "onnxruntime-cpu"

# The first argument of the script when it is started as the child process of a bulk sample.
BULK_CHILD = "--bulk-child"

# The names ONNX Runtime has for the two ways it is run here.
_CPU_PROVIDER = "CPUExecutionProvider"
_COREML_PROVIDER = "CoreMLExecutionProvider"

# How Core ML is asked to run the network: as an ML program, on the CPU and the GPU. Its
# other model format was slower and gave embeddings that were off by about 2%.
_COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}

# What the record of ONNX Runtime through Core ML says of its threads.
_COREML_THREADS_NOTE = (
    "Core ML has no setting for threads. The threads above are those of ONNX Runtime, for "
    "the operations that Core ML leaves to its CPU provider, and are left at its default."
)

# The names of the input and the output of the graph Essentia loads.
_GRAPH_INPUT = "serving_default_melspectrogram"
_GRAPH_OUTPUT = "PartitionedCall:1"

# The names of the input and the output of the ONNX model.
_ONNX_INPUT = "melspectrogram"
_ONNX_OUTPUT = "embeddings"

# How Essentia is told to load a track: at the sample rate the network was trained on, and
# with the fastest of its five ways of resampling when it is timed. That is not the one it
# uses when none is asked for, which its own help gives as 1.
_ESSENTIA_SAMPLE_RATE = 16000
ESSENTIA_TIMED_QUALITY = 4
ESSENTIA_DEFAULT_QUALITY = 1

# The variable of the environment that tells the TensorFlow inside Essentia how many threads
# to work on one operation with. TensorFlow reads it once in a process, when Essentia first
# runs a model there, and keeps that number for every model of the process: another number
# needs another process. Unset, it takes one thread for every core of the machine. Its other
# threads, which run operations side by side, are left as they are by default.
ESSENTIA_THREADS = "TF_NUM_INTRAOP_THREADS"


class Disagreement(RuntimeError):
    """The systems of a level do not compute the same thing, so they are not timed."""


@dataclass(frozen=True)
class System:
    """One of the systems that are compared at the level of the network.

    Attributes:
        name: What the system is called in the samples and in a report.
        settings: What the system was run with, as plain values a report can print: the
            library and its version, the size of a batch, and whatever else decides how
            fast it is.
        embed: Gives the embeddings of one batch. It takes a float32 NumPy array of shape
            (batch, 128, 96) and returns one of shape (batch, 1280), with every value
            worked out.
    """

    name: str
    settings: Mapping[str, object]
    embed: Callable[[Any], Any]


@dataclass(frozen=True)
class TrackSystem:
    """One of the systems that are compared on audio files, one track at a time.

    Attributes:
        name: What the system is called in the samples and in a report.
        settings: What the system was run with, as plain values a report can print.
        analyze: Takes one file, by its path, all the way to the vector of its track, which
            is worked out when the call returns. Nothing is done with what it returns when
            it is timed.
    """

    name: str
    settings: Mapping[str, object]
    analyze: Callable[[Path], Any]


def full_batches[P](patches: Sequence[P], size: int) -> list[Sequence[P]]:
    """Cut the patches into batches of `size`, in order.

    Raises:
        ValueError: If the patches do not fill the last batch. One of the systems takes
            full batches only.
    """
    if len(patches) % size != 0:
        raise ValueError(f"{len(patches)} patches do not make full batches of {size}")
    return [patches[start : start + size] for start in range(0, len(patches), size)]


def prepare_patches(paths: Iterable[Path], count: int) -> tuple[Any, list[Path]]:
    """Make the patches every system is given, from audio files, as this package makes them.

    The files are decoded and turned into patches one after another, in the order given,
    until there are enough patches. The patches of each file are kept in their order, and
    the first `count` of them all are taken.

    The method and its preparation are what the package offers in the open. Decoding has no
    public name, so it is taken from the internal module that holds it.

    Returns:
        The patches as a float32 NumPy array of shape (count, 128, 96), and the files they
        came from.

    Raises:
        ValueError: If all the files together give fewer patches than `count`.
    """
    from mlx_music_similarity.audio._ffmpeg import decode
    from mlx_music_similarity.methods import DiscogsEffnet

    np = _library("numpy")
    method = DiscogsEffnet()
    parts: list[Any] = []
    used: list[Path] = []
    missing = count
    for path in paths:
        if missing <= 0:
            break
        parts.append(np.array(method.prepare(decode(path, method.audio))))
        used.append(path)
        missing -= len(parts[-1])
    if missing > 0:
        raise ValueError(f"the files give {count - missing} patches, and {count} are needed")
    return np.ascontiguousarray(np.concatenate(parts)[:count]), used


def network_systems(onnx: Path, essentia_graph: Path, *, onnxruntime_threads: int) -> list[System]:
    """Make the four systems that are compared at the level of the network.

    This package comes first: it is what the others are held against. Essentia and the two
    sessions of ONNX Runtime load their models here. This package reads its weights from
    the cache folder the first time it is given a batch. Essentia uses the threads this
    process was told to give it, if any: see `use_essentia_threads`.

    Args:
        onnx: The ONNX file of the model, which takes batches of any size.
        essentia_graph: The frozen TensorFlow graph of the model, for batches of 64.
        onnxruntime_threads: How many threads ONNX Runtime on the CPU works on one
            operation with.
    """
    return [
        _this_package(),
        _essentia(essentia_graph),
        onnxruntime_cpu(onnx, onnxruntime_threads),
        _onnxruntime(
            "onnxruntime-coreml", onnx, [(_COREML_PROVIDER, _COREML_OPTIONS), _CPU_PROVIDER]
        ),
    ]


def onnxruntime_cpu(onnx: Path, threads: int) -> System:
    """Make the system that runs the ONNX model with ONNX Runtime on the CPU.

    Args:
        onnx: The ONNX file of the model, which takes batches of any size.
        threads: How many threads the session works on one operation with.
    """
    return _onnxruntime(ONNXRUNTIME_CPU, onnx, [_CPU_PROVIDER], threads=threads)


class EssentiaProcess:
    """Essentia at the level of the network, in a process of its own with so many threads.

    TensorFlow takes its number of threads once in a process, so every number that is tried
    needs a process. The process is started when this is made, and is told its threads
    before it loads anything. It loads the model the first time it is asked for a sample,
    and keeps it until it is closed.
    """

    def __init__(self, graph: Path, threads: int) -> None:
        """Start the process.

        Args:
            graph: The frozen TensorFlow graph of the model, for batches of 64.
            threads: How many threads Essentia's TensorFlow works on one operation with.
        """
        self._graph = graph
        self._pool = multiprocessing.get_context("spawn").Pool(
            1, initializer=use_essentia_threads, initargs=(threads,)
        )

    def measure(self, batches: Sequence[Any]) -> Sample:
        """Take the sample of one pass over the batches in the process, as `measure` takes it.

        The batches are sent to the process before the pass, and what the sample was is sent
        back after it: neither is in what is timed.
        """
        sample: Sample = self._pool.apply(_essentia_pass, (self._graph, batches))
        return sample

    def close(self) -> None:
        """End the process."""
        self._pool.terminate()
        self._pool.join()


def largest_differences(systems: Sequence[System], batch: Any) -> dict[str, float]:
    """Run every system on one batch, and say how far each is from the first of them.

    Returns:
        For every system but the first, by its name, the largest difference between one of
        its values and the first system's value at the same place, whatever the sign.

    Raises:
        RuntimeError: If a system does not give float32 embeddings of 1280 values for
            every patch of the batch.
    """
    embeddings = {system.name: system.embed(batch) for system in systems}
    for name, given in embeddings.items():
        if given.shape != (len(batch), EMBEDDING_SIZE) or given.dtype != "float32":
            raise RuntimeError(
                f"{name} gave {given.dtype} values of shape {given.shape} for a batch of "
                f"{len(batch)} patches"
            )
    reference, *others = embeddings
    return {name: float(abs(embeddings[name] - embeddings[reference]).max()) for name in others}


def refuse_disagreement(
    differences: Mapping[str, float], *, limit: float = AGREEMENT_LIMIT
) -> None:
    """Refuse to go on when a system's embeddings are too far from the reference.

    Args:
        differences: The largest difference of every system, by its name.
        limit: The most a difference may be.

    Raises:
        Disagreement: If a difference is above the limit, or is not a number. The message
            names every such system.
    """
    apart = {
        name: difference
        for name, difference in differences.items()
        if math.isnan(difference) or difference > limit
    }
    if apart:
        found = ", ".join(f"{name} by {difference:.3g}" for name, difference in apart.items())
        raise Disagreement(
            f"the systems do not give the same embeddings: the limit is {limit:.3g}, and "
            f"these differ by more: {found}"
        )


def require_provider(providers: Sequence[str], wanted: str) -> None:
    """Refuse a session of ONNX Runtime that does not run with the provider it was asked for.

    ONNX Runtime does not fail when it cannot use a provider or one of its options: it goes
    on with the next one, which here is the CPU. What would then be measured is not what the
    system is named after.

    Args:
        providers: The providers of the session, in the order it uses them.
        wanted: The provider that has to come first.

    Raises:
        RuntimeError: If another provider comes first, or there is none.
    """
    if not providers or providers[0] != wanted:
        raise RuntimeError(f"ONNX Runtime was asked for {wanted} and runs with {list(providers)}")


def onnxruntime_threads(*, intra_op: int, inter_op: int) -> dict[str, object]:
    """Give how many threads a session of ONNX Runtime was set to use, for a report.

    Args:
        intra_op: The threads the options of the session give it to work on one operation.
        inter_op: The threads they give it to run operations side by side.
    """
    return {
        "intra_op_num_threads": intra_op,
        "inter_op_num_threads": inter_op,
        "num_threads_note": (
            "as the options of the session report them: 0 is ONNX Runtime's default, which "
            "leaves the number to it"
        ),
    }


def one_of_each_kind(files: Iterable[AudioFile]) -> list[AudioFile]:
    """Choose the files that are measured one at a time: one of every length and format.

    The file of a kind is the first of it, and the files chosen stay in the order given. The
    generated set has the files of a kind in the order of their seeds, so of that set the
    files with the lowest seed are chosen.
    """
    first: dict[tuple[float, str], AudioFile] = {}
    for file in files:
        first.setdefault((file.seconds, file.format), file)
    return list(first.values())


def track_systems(essentia_graph: Path) -> list[TrackSystem]:
    """Make the two systems that are compared one track at a time: this package, then Essentia.

    Essentia loads its model here. This package reads its weights from the cache folder the
    first time it computes in this process, which `track_cosines` has it do.

    Args:
        essentia_graph: The frozen TensorFlow graph of the model, for batches of 64.
    """
    return [
        TrackSystem(PACKAGE, package_settings(workers=1), _analyze_with_this_package()),
        TrackSystem(
            ESSENTIA,
            essentia_settings(essentia_graph, processes=1, threads=essentia_threads()),
            essentia_vectors(essentia_graph),
        ),
    ]


def package_settings(*, workers: int) -> dict[str, object]:
    """Give what this package is run with when it takes audio files, for a report.

    Args:
        workers: How many tracks an analysis decodes at the same time.
    """
    from mlx_music_similarity.methods import DiscogsEffnet

    method = DiscogsEffnet()
    return {
        "library": "mlx-music-similarity",
        "version": version("mlx-music-similarity"),
        "mlx_version": version("mlx"),
        "method": method.name,
        "batch_size": method.batch_size,
        "workers": workers,
    }


def use_essentia_threads(threads: int) -> None:
    """Tell Essentia in this process, and in the processes it starts, how many threads to use.

    It has to be told before Essentia first runs a model in the process: from then on the
    process keeps the number it had.
    """
    os.environ[ESSENTIA_THREADS] = str(threads)


def essentia_threads() -> int | None:
    """Give how many threads Essentia in this process was told to use, or null if none."""
    told = os.environ.get(ESSENTIA_THREADS)
    return None if told is None else int(told)


def essentia_thread_settings(threads: int | None) -> dict[str, object]:
    """Give how many threads Essentia's TensorFlow worked on one operation with, for a report.

    Args:
        threads: The number it was told, or null if it was told none and took its default.
    """
    if threads is None:
        return {
            "threads": os.cpu_count(),
            "threads_note": "not set: TensorFlow's default, one thread for every core",
        }
    return {
        "threads": threads,
        "threads_note": (
            f"set with {ESSENTIA_THREADS}; the threads that run operations side by side "
            "are at TensorFlow's default"
        ),
    }


def essentia_settings(graph: Path, *, processes: int, threads: int | None) -> dict[str, object]:
    """Give what Essentia is run with when it takes audio files, for a report.

    Args:
        graph: The frozen TensorFlow graph of the model.
        processes: How many processes share the files out between them.
        threads: How many threads each process was told to use, or null if none.
    """
    return {
        "library": "essentia-tensorflow",
        "version": version("essentia-tensorflow"),
        "loader": "MonoLoader",
        "sample_rate": _ESSENTIA_SAMPLE_RATE,
        "resample_quality": ESSENTIA_TIMED_QUALITY,
        "resample_quality_note": (
            "chosen in Essentia's favour: 4 is the fastest of its settings, and loading a "
            "track takes it several times as long at 1, which is its default"
        ),
        "algorithm": "TensorflowPredictEffnetDiscogs",
        "graph": graph.name,
        "output": _GRAPH_OUTPUT,
        "processes": processes,
        **essentia_thread_settings(threads),
    }


def essentia_vectors(
    graph: Path, *, resample_quality: int = ESSENTIA_TIMED_QUALITY
) -> Callable[[Path], Any]:
    """Load the model into Essentia, and give what takes a file to the vector of its track.

    A file is loaded as mono at 16 kHz by Essentia's own loader. Its predictor for this
    model cuts the spectrogram into patches and runs the graph on them, and the vector is
    the mean of the embeddings of the patches, as a float32 NumPy array of 1280 values. The
    predictor is made once, here, and the loader anew for every file, since it is made for
    one file.

    Essentia is told to log neither information nor warnings. It would otherwise write
    thousands of lines for a track, which costs it time.

    Args:
        graph: The frozen TensorFlow graph of the model, for batches of 64.
        resample_quality: Which of its ways of resampling the loader uses, from 0, the most
            exact, to 4, the fastest. The fastest is what is timed.
    """
    essentia = _library("essentia")
    standard = _library("essentia.standard")
    essentia.log.infoActive = False
    essentia.log.warningActive = False
    predict = standard.TensorflowPredictEffnetDiscogs(
        graphFilename=str(graph), output=_GRAPH_OUTPUT
    )

    def vector(path: Path) -> Any:
        audio = standard.MonoLoader(
            filename=str(path),
            sampleRate=_ESSENTIA_SAMPLE_RATE,
            resampleQuality=resample_quality,
        )()
        return predict(audio).mean(axis=0)

    return vector


def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    """Give the cosine of the angle between two vectors of the same length.

    It is 1 for vectors that point the same way, however long each is, and 0 for vectors at
    a right angle.
    """
    return math.sumprod(first, second) / math.sqrt(
        math.sumprod(first, first) * math.sumprod(second, second)
    )


def track_cosines(files: Sequence[AudioFile], essentia: Callable[[Path], Any]) -> dict[str, float]:
    """Say how close this package's vector of every file is to Essentia's.

    The public interface of this package has no way to read the vector of a track back out
    of a library. So the vector is made here with the three steps of the method, which are
    the steps an analysis runs: the file is decoded as the method asks, and its samples are
    prepared, computed and combined. Decoding has no public name, so it is taken from the
    internal module that holds it.

    Args:
        files: The files.
        essentia: Gives Essentia's vector of a file: the `analyze` of its system.

    Returns:
        For every file, by the name a report has for it, the cosine between the two vectors.
    """
    from mlx_music_similarity.audio._ffmpeg import decode
    from mlx_music_similarity.methods import DiscogsEffnet

    np = _library("numpy")
    method = DiscogsEffnet()
    cosines = {}
    for file in files:
        patches = method.prepare(decode(file.path, method.audio))
        ours = np.array(method.combine(method.compute(patches)))
        cosines[file.name] = cosine(ours.tolist(), essentia(file.path).tolist())
    return cosines


def refuse_low_cosines(
    cosines: Mapping[str, float], *, limit: float, resample_quality: int
) -> None:
    """Refuse to go on when the two systems' vectors of a file are too far apart.

    Args:
        cosines: The cosine between the two vectors of every file, by the name of the file.
        limit: The least a cosine may be.
        resample_quality: The setting of Essentia's loader the cosines were taken at, for
            the message.

    Raises:
        Disagreement: If a cosine is under the limit, or is not a number. The message names
            every such file.
    """
    low = {name: value for name, value in cosines.items() if math.isnan(value) or value < limit}
    if low:
        found = ", ".join(f"{name} with {value:.4f}" for name, value in low.items())
        raise Disagreement(
            f"the two systems do not give the same vectors: with Essentia's loader at "
            f"resampleQuality={resample_quality} the cosine between them must be at least "
            f"{limit}, and these files are under it: {found}"
        )


def bulk_child_arguments(
    interpreter: str,
    script: Path,
    *,
    system: str,
    count: int,
    threads: int,
    essentia_graph: Path,
    files: Sequence[Path],
) -> list[str]:
    """Give the argument list that starts the child process of one bulk sample.

    The child is the script of the benchmark again, told by its first argument that it is a
    child. `bulk_child` reads the arguments after that one.

    Args:
        interpreter: The Python that runs the child: the one that runs the benchmark.
        script: The script of the benchmark.
        system: The name of the system the child runs.
        count: For this package the workers of its analysis, for Essentia its processes.
        threads: For Essentia the threads each of its processes is told to use. This
            package has no such setting, and its child does not look at the number.
        essentia_graph: The frozen TensorFlow graph of the model. Every child is given it,
            and only Essentia's loads it.
        files: The audio files, all of which the child analyses.
    """
    return [
        interpreter,
        str(script),
        BULK_CHILD,
        system,
        str(count),
        str(threads),
        str(essentia_graph),
        *(str(file) for file in files),
    ]


def start_quietly(arguments: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run a program to its end with nothing of it shown, and give how it ended.

    What the program writes to its standard output is thrown away. What it writes to its
    standard error is kept, for the case that it fails. It reads nothing from the terminal.
    """
    return subprocess.run(
        arguments,
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def run_child(
    arguments: Sequence[str],
    *,
    start: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = start_quietly,
) -> None:
    """Run the child process of a bulk sample to its end. This is what such a sample times.

    Args:
        arguments: The argument list of the child, as `bulk_child_arguments` gives it.
        start: Runs the child, and gives its exit status and what it wrote to its standard
            error.

    Raises:
        RuntimeError: If the child ends with another status than 0. The message has the
            status and everything the child wrote to its standard error.
    """
    ended = start(arguments)
    if ended.returncode != 0:
        raise RuntimeError(
            f"the child process of a bulk sample failed with status {ended.returncode}, "
            f"and wrote:\n{ended.stderr}"
        )


def bulk_child(arguments: Sequence[str]) -> None:
    """Be the child process of a bulk sample: analyse all the files with one system.

    This package is given all the files in one library and analyses them with so many
    workers. Essentia shares them out between so many processes, or works through them in
    this process when it is to use one, and every process that runs it is told how many
    threads to use.

    Args:
        arguments: What `bulk_child_arguments` puts after the argument that marks a child:
            the system, its number of workers or processes, Essentia's threads, the graph
            and the files.

    Raises:
        SystemExit: With a message, and so with a status that says failure, if the system
            is not known or not every file got a vector.
    """
    system, count, threads, graph, *files = arguments
    paths = [Path(file) for file in files]
    if system == PACKAGE:
        made = _bulk_with_this_package(paths, int(count))
    elif system == ESSENTIA:
        use_essentia_threads(int(threads))
        made = _bulk_with_essentia(paths, int(count), Path(graph))
    else:
        sys.exit(f"there is no system {system!r} to analyse in bulk with")
    if made != len(paths):
        sys.exit(f"only {made} of the {len(paths)} tracks got a vector")


def best_point[P](samples: Mapping[P, Sequence[Sample]]) -> P:
    """Give the point of a sweep whose samples have the lowest median of wall seconds.

    A sweep measures one system at several values of a setting, its points. Of points with
    the same median, the first one is given.
    """
    return min(
        samples, key=lambda point: median([sample.wall_seconds for sample in samples[point]])
    )


def _this_package() -> System:
    """Make the system that runs the network of this package, on MLX.

    A batch goes to the method's compute step, as the batches of an analysis do. That step
    only sets the embeddings up, so MLX is told to work them out, and they are copied into
    a NumPy array, before the call returns: a clock around the call stops after both.
    """
    import mlx.core as mx

    from mlx_music_similarity.methods import DiscogsEffnet

    np = _library("numpy")
    method = DiscogsEffnet()

    def embed(batch: Any) -> Any:
        embeddings = method.compute(mx.array(batch))
        mx.eval(embeddings)
        return np.array(embeddings)

    settings = {
        "library": "mlx-music-similarity",
        "version": version("mlx-music-similarity"),
        "mlx_version": version("mlx"),
        "method": method.name,
        "batch_size": BATCH_SIZE,
    }
    return System("mlx", settings, embed)


def _essentia(graph: Path) -> System:
    """Make the system that runs the frozen graph with Essentia's TensorFlow predictor.

    Essentia is told to log neither information nor warnings. It would otherwise write
    thousands of lines during a run, which costs it time.
    """
    essentia = _library("essentia")
    standard = _library("essentia.standard")
    essentia.log.infoActive = False
    essentia.log.warningActive = False
    predict = standard.TensorflowPredict(
        graphFilename=str(graph), inputs=[_GRAPH_INPUT], outputs=[_GRAPH_OUTPUT]
    )

    def embed(batch: Any) -> Any:
        # The graph takes its patches as (batch, 1, 128, 96) and gives (batch, 1, 1, 1280).
        pool = essentia.Pool()
        pool.set(_GRAPH_INPUT, batch[:, None, :, :])
        return predict(pool)[_GRAPH_OUTPUT].reshape(len(batch), -1)

    settings = {
        "library": "essentia-tensorflow",
        "version": version("essentia-tensorflow"),
        "algorithm": "TensorflowPredict",
        "graph": graph.name,
        "batch_size": BATCH_SIZE,
        **essentia_thread_settings(essentia_threads()),
    }
    return System(ESSENTIA, settings, embed)


def _essentia_pass(graph: Path, batches: Sequence[Any]) -> Sample:
    """Take the sample of one pass of Essentia over the batches, in a process of its own."""
    return measure(_kept_essentia(graph).embed, batches)


@cache
def _kept_essentia(graph: Path) -> System:
    """Load the graph into Essentia the first time a process asks, and keep it from then on."""
    return _essentia(graph)


def _onnxruntime(
    name: str, model: Path, providers: Sequence[Any], *, threads: int | None = None
) -> System:
    """Make a system that runs the ONNX model in a session with the providers given.

    A provider is a name, or a pair of a name and its options. The session works on one
    operation with `threads` threads, or with as many as ONNX Runtime chooses when that is
    not given. The threads the session has are read back from it for the settings.

    Raises:
        RuntimeError: If the session does not run with the first of the providers.
    """
    onnxruntime = _library("onnxruntime")
    options = onnxruntime.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(
        str(model), sess_options=options, providers=list(providers)
    )
    first = providers[0]
    wanted = first if isinstance(first, str) else first[0]
    require_provider(session.get_providers(), wanted)

    def embed(batch: Any) -> Any:
        return session.run([_ONNX_OUTPUT], {_ONNX_INPUT: batch})[0]

    options = session.get_session_options()
    settings = {
        "library": "onnxruntime",
        "version": version("onnxruntime"),
        "model": model.name,
        "providers": list(providers),
        **onnxruntime_threads(
            intra_op=options.intra_op_num_threads, inter_op=options.inter_op_num_threads
        ),
        **({"threads_note": _COREML_THREADS_NOTE} if wanted == _COREML_PROVIDER else {}),
        "batch_size": BATCH_SIZE,
    }
    return System(name, settings, embed)


def _analyze_with_this_package() -> Callable[[Path], None]:
    """Give what has this package analyse one file, through its public interface only.

    Every file gets a library of its own, is added to it and is analysed with one worker,
    as someone with a single track would do it. The vector is worked out when the analysis
    returns, and stays in the library.
    """
    from mlx_music_similarity import Library

    def analyze(path: Path) -> None:
        library = Library()
        library.add_track(path)
        failed = library.analyze(workers=1).failed
        if failed:
            raise RuntimeError(f"this package could not analyse {path}: {failed}")

    return analyze


def _bulk_with_this_package(paths: Sequence[Path], workers: int) -> int:
    """Analyse all the files in one library of this package, and count those that got a vector.

    Why a file got none is written to the standard error.
    """
    from mlx_music_similarity import Library

    library = Library()
    added = library.add_tracks(paths)
    report = library.analyze(workers=workers)
    for key, error in {**added.failed, **report.failed}.items():
        print(f"{key}: {error!r}", file=sys.stderr)
    return len(report.analyzed)


def _bulk_with_essentia(paths: Sequence[Path], processes: int, graph: Path) -> int:
    """Take all the files to their vectors with Essentia, and count the vectors made.

    With more than one process the files wait in one queue, and every process takes the next
    file from it when it is done with the one before. Each process loads Essentia and the
    model for itself, when it gets its first file, and uses as many threads as this one was
    told to. With one process no other process is
    started: this one does the work, and so does not pay for starting a second.
    """
    if processes == 1:
        vector = essentia_vectors(graph)
        vectors = [vector(path) for path in paths]
    else:
        with multiprocessing.get_context("spawn").Pool(processes) as pool:
            vectors = pool.map(partial(_vector_in_worker, graph), paths, chunksize=1)
    return sum(1 for vector in vectors if vector.shape == (EMBEDDING_SIZE,))


def _vector_in_worker(graph: Path, path: Path) -> Any:
    """Give Essentia's vector of a file, in one of the processes that share the files out."""
    return _kept_essentia_vectors(graph)(path)


@cache
def _kept_essentia_vectors(graph: Path) -> Callable[[Path], Any]:
    """Load the model into Essentia the first time a process asks, and keep it from then on."""
    return essentia_vectors(graph)


def _library(name: str) -> Any:
    """Load NumPy, Essentia or ONNX Runtime by its name, when a function needs it.

    They are named in text and not in an import statement because the type checker runs
    where they are not installed, and would stop at an import it cannot follow. What they
    give is therefore not type-checked.
    """
    return importlib.import_module(name)
