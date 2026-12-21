"""Measure how fast this package is beside the other ways of running the same model.

This is run by hand, from the root of the repository, in an environment that has the
`benchmark` dependency group as well as the package, and with the weights of the package in
its cache folder:

    UV_PROJECT_ENVIRONMENT=.venv-tools uv run --python 3.14 --group benchmark \
        python benchmarks/run.py --onnx MODEL.onnx --essentia-graph MODEL.pb --audio FOLDER

The version of Essentia that is locked has wheels for Python 3.14 only, and the project's
everyday Python is 3.12, so the benchmark has an environment of its own, `.venv-tools`: the
command makes it the first time and leaves the everyday `.venv` as it is.

Three levels are measured, and `--levels` picks some of them:

- `network`, the network alone. This package, Essentia, ONNX Runtime on the CPU and ONNX
  Runtime through Core ML are given the same patches, and what is compared is the patches
  they get through in a second. The threads Essentia's TensorFlow and ONNX Runtime on the
  CPU work on one operation with are tuned first, as the bulk level is tuned (below). The
  TensorFlow inside Essentia takes its number of threads once in a process, so every number
  that is tried for it is measured in a process of its own, and the number chosen is the
  one Essentia has in the process of the benchmark: at this level and one track at a time.
- `track`, one track at a time. This package and Essentia are given the same six files, one
  of every length and format, each file in a call of its own, and what is compared is the
  seconds a track takes from its file to its vector. This package goes through its public
  interface, with a new library and an analysis with one worker for every file. Essentia
  loads a file with its own loader and runs its predictor for this model.
- `bulk`, all the files at once. What is compared is the tracks a system gets through in a
  second when it may spread the work: this package over the workers of one analysis,
  Essentia over processes that take the files one by one from a shared queue, each process
  with so many threads for TensorFlow. How many of either is tuned first, for Essentia its
  processes together with their threads: every point that is tried is measured in the same
  rounds, one to warm up and three that are kept, and each system goes on with the point
  whose median was best.

Before anything is timed, the systems of every level that was asked for are held against
each other, and a run whose systems do not compute the same thing ends there, with a message
and nothing measured. Only the tuning of the network level comes before that, since Essentia
has to be told its threads before it is first loaded in the process. The systems of the
network level are compared on the embeddings of one batch. The two that take audio files
are compared by the cosine between their vectors of every file that is measured one track
at a time: with Essentia's loader as it is by default, which is what decides whether they
compute the same thing, and with the faster setting of it that is timed, which moves
Essentia's own vectors by an amount that depends on the audio.

The audio is the set the benchmark generates for itself. A file of the set that is not in
the folder yet is written there with ffmpeg, and the files that are there are used as they
are. The hash of every file is taken either way, since it is the hashes that say which
audio a run measured.

`--tracks FOLDER` measures with the audio files of a folder of real tracks in place of
`--audio FOLDER` and the generated set. The bulk level then takes all of them, the level of
one track at a time the first six by name, and the network level makes its patches from the
longest ones, and is refused when all of them together do not give enough patches. The names
of real tracks stay out of the results file and the summary: each track is recorded under a
label for its place in the folder by name, `track-01.flac` and so on.

The systems of a level are measured in rounds, each of them once a round in a shuffled
order, and `--seed` decides the orders, for every level by itself. After three warm-up
rounds, 100 rounds are kept at every level, however the times come out: a run that went on
until its medians looked precise enough would end at a moment chosen by the times, and its
intervals would then cover less often than they say. `--rounds` sets another number, for a
trial run with fewer or a run with more. It may not be under 2, since the interval of a
median cannot be taken of one round.

At the first two levels the systems stay loaded in the process of the benchmark, and the
warm-up rounds take in what a system does only once. A bulk sample is a process of its own,
started for that sample with the interpreter of the benchmark, and it is the whole of that
process, as the benchmark sees it: from just before it is started until it has ended, with
its start, its imports and the loading of its model, for both systems alike. So nothing
stays loaded from one bulk sample to the next, and all the warm-up rounds warm there is the
file cache of the machine.

A run ends in a results file and a summary. The file is JSON and holds every sample as it
was taken, with the machine, the versions, the commit of this repository and the audio of
the run, and nothing that says whose machine it is. `--results` says where it is written.
Without it, it goes into the folder `results` beside this script, under a name made of the
day and the model of the machine, and a file that is there already is only written over
with `--overwrite`. The summary is worked out from the file alone and is all that goes to
the standard output. What the run says of its progress goes to the standard error.

    uv run python benchmarks/run.py --summary RESULTS.json

prints the summary of a results file again and measures nothing. It needs none of the other
systems, so it works in the everyday environment.

A run of fewer than 100 rounds is a trial: its results file and its summary say that it is
not one to publish.
"""

import argparse
import json
import platform
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

# The script is started by its path, which puts its own folder on the import path. Its
# modules are imported from the root of the repository, here as in the tests, so the root
# is put there too.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._audio import (
    AudioFile,
    default_set,
    describe_folder,
    file_name,
    generate,
    run_program,
    sha256_of,
)
from benchmarks._report import (
    CosineCheck,
    Tuning,
    bulk_record,
    document,
    environment,
    network_record,
    results_name,
    summary,
    track_record,
)
from benchmarks._rounds import Rounds, check_then_measure, run_rounds
from benchmarks._systems import (
    AGREEMENT_LIMIT,
    BATCH_SIZE,
    BULK_CHILD,
    COSINE_LIMIT,
    ESSENTIA,
    ESSENTIA_DEFAULT_QUALITY,
    ESSENTIA_TIMED_QUALITY,
    ONNXRUNTIME_CPU,
    PACKAGE,
    TIMED_COSINE_LIMIT,
    Disagreement,
    EssentiaProcess,
    best_point,
    bulk_child,
    bulk_child_arguments,
    essentia_settings,
    essentia_vectors,
    full_batches,
    largest_differences,
    network_systems,
    one_of_each_kind,
    onnxruntime_cpu,
    package_settings,
    prepare_patches,
    refuse_disagreement,
    refuse_low_cosines,
    run_child,
    track_cosines,
    track_systems,
    use_essentia_threads,
)
from benchmarks._timing import Sample, measure, measure_tracks, take_sample

# The levels, by the names they are picked with, in the order they are measured.
_LEVELS = ("network", "track", "bulk")

# How many batches a system is given in one timed pass at the level of the network.
_PASS_BATCHES = 10

# The rounds that are run before the first one that is kept.
_WARM_UP = 3

# The rounds that are kept at every level of a full run.
_ROUNDS = 100

# The fewest rounds a run may be told to keep: the interval of a median cannot be taken of
# fewer.
_FEWEST_ROUNDS = 2

# What is tried when the network level is tuned: the threads Essentia's TensorFlow and ONNX
# Runtime on the CPU work on one operation with. The twelve cores of the machine the
# benchmark was written on are tried, and one number past them, so that a system whose best
# is all the cores is not chosen at the edge of what was tried.
_NETWORK_SWEEP: dict[str, list[dict[str, int]]] = {
    system: [{"threads": threads} for threads in (2, 4, 6, 8, 12, 16)]
    for system in (ESSENTIA, ONNXRUNTIME_CPU)
}

# What is tried when the bulk level is tuned: for this package the workers of its analysis,
# for Essentia the processes it runs in together with the threads of each. Essentia's
# points keep the threads of all its processes near the twelve cores of the machine the
# benchmark was written on, and one point has half as many.
_BULK_SWEEP: dict[str, list[dict[str, int]]] = {
    PACKAGE: [{"workers": workers} for workers in (1, 2, 4, 8)],
    ESSENTIA: [
        {"processes": processes, "threads": threads}
        for processes, threads in ((2, 6), (3, 4), (4, 3), (6, 1), (6, 2), (12, 1))
    ],
}

# The rounds every point that is tried is measured for, the first of which is a warm-up.
_SWEEP_WARM_UP = 1
_SWEEP_ROUNDS = 3

# How many files of a folder of real tracks are measured one track at a time.
_REAL_TRACKS_ONE_AT_A_TIME = 6

# Where a results file goes when the run is not told where to write it.
_RESULTS = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Limits:
    """How many rounds a level is measured for: those run to warm up, then those kept."""

    warm_up: int
    rounds: int


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the benchmark as the arguments say, write its results file and print its summary.

    Started as the child process of a bulk sample, it is that child and measures nothing.
    Asked for the summary of a results file, it prints that and measures nothing either.

    Raises:
        SystemExit: With a message, if the arguments cannot be run with, if the results file
            is there already and may not be written over, if the audio does not do for a
            level that was asked for, or if the systems of a level do not compute the same
            thing.
    """
    given = sys.argv[1:] if arguments is None else list(arguments)
    if given[:1] == [BULK_CHILD]:
        bulk_child(given[1:])
        return
    parser = _parser()
    options = parser.parse_args(given)
    if options.summary is not None:
        print(summary(json.loads(options.summary.read_text(encoding="utf-8"))))
        return
    if options.onnx is None or options.essentia_graph is None:
        parser.error("a run needs --onnx and --essentia-graph")
    if options.audio is None and options.tracks is None:
        parser.error("a run needs one of --audio and --tracks")
    started = _now()
    found = environment(
        run_program,
        version,
        python=platform.python_version(),
        weights=_pinned_weights(),
        onnx=options.onnx,
        essentia_graph=options.essentia_graph,
        repository=Path(__file__).resolve().parent.parent,
    )
    results = options.results or _RESULTS / results_name(started, found["machine_model"])
    if results.exists() and not options.overwrite:
        sys.exit(
            f"{results} is there already: give --overwrite to write over it, or --results "
            "to write somewhere else"
        )
    limits = Limits(_WARM_UP, options.rounds)
    real_tracks = options.tracks is not None
    files = describe_folder(options.tracks) if real_tracks else audio_set(options.audio)
    if not files:
        sys.exit(f"there is no audio file in {options.tracks}")
    _say(f"Audio: {len(files)} files in {options.tracks if real_tracks else options.audio}")
    try:
        levels = measured_levels(options, files, limits, real_tracks=real_tracks)
    except Disagreement as error:
        sys.exit(f"nothing was measured: {error}")
    record = document(
        started=started,
        ended=_now(),
        seed=options.seed,
        limits=asdict(limits),
        trial=options.rounds < _ROUNDS,
        environment=found,
        real_tracks=real_tracks,
        audio=files,
        levels=levels,
    )
    written = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(written, encoding="utf-8")
    _say(f"Results: {results}\n")
    # The summary is made from what the file holds, as it will be when it is asked for again.
    print(summary(json.loads(written)))


def measured_levels(
    options: argparse.Namespace, files: Sequence[AudioFile], limits: Limits, *, real_tracks: bool
) -> dict[str, dict[str, Any]]:
    """Measure the levels that were asked for, and give each as a results file holds it.

    They are measured in the order of `_LEVELS` and given in that order, by their names.
    Before the first of them is measured, the systems of every one of them are loaded and
    held against each other.

    Args:
        options: The arguments of the script.
        files: The audio files of the run.
        limits: The numbers that decide how many rounds a level is measured for.
        real_tracks: Whether the files are real tracks and not the generated set.

    Raises:
        Disagreement: If the systems of a level do not compute the same thing. Nothing has
            been measured then.
    """
    # Every level draws its orders from a generator of its own, so that a level has the
    # same orders whether or not the levels before it were measured.
    levels: dict[str, Callable[[], Callable[[], dict[str, Any]]]] = {}
    if "network" in options.levels:
        levels["network"] = partial(
            network_level,
            files,
            options.onnx,
            options.essentia_graph,
            limits,
            random.Random(options.seed),
        )
    if "track" in options.levels:
        levels["track"] = partial(
            track_level,
            one_at_a_time(files, real_tracks=real_tracks),
            options.essentia_graph,
            limits,
            random.Random(options.seed),
        )
    if "bulk" in options.levels:
        # The bulk level has nothing to check before it is measured: every sample of it is
        # a process that fails when a track gets no vector.
        levels["bulk"] = lambda: partial(
            bulk_level, files, options.essentia_graph, limits, random.Random(options.seed)
        )
    return check_then_measure(levels)


def audio_set(folder: Path) -> list[AudioFile]:
    """Give the record of every file of the generated set, writing those that are not there."""
    recipes = default_set()
    generate([recipe for recipe in recipes if not (folder / file_name(recipe)).is_file()], folder)
    return [
        AudioFile(path, sha256_of(path), recipe.format, float(recipe.seconds), path.name)
        for recipe in recipes
        for path in [folder / file_name(recipe)]
    ]


def one_at_a_time(files: Sequence[AudioFile], *, real_tracks: bool) -> list[AudioFile]:
    """Choose the files that are measured one track at a time.

    Of the generated set they are one of every length and format. Real tracks come in the
    order of their names, and the first six are taken, or all when there are fewer.
    """
    if real_tracks:
        return list(files[:_REAL_TRACKS_ONE_AT_A_TIME])
    return one_of_each_kind(files)


def network_level(
    files: Sequence[AudioFile], onnx: Path, essentia_graph: Path, limits: Limits, rng: random.Random
) -> Callable[[], dict[str, Any]]:
    """Tune the threads, load the four systems, see that they agree, and give what times them.

    The patches are made once, before anything is timed, from the longest files of the set,
    which need the fewest files for them. Then the threads of Essentia and of ONNX Runtime
    on the CPU are tuned on them: the numbers Essentia is tried with are each in a process
    of its own, which ends with the tuning. Essentia in this process is told the number
    chosen for it before it is loaded, and so is every model it loads in this process
    after, those of the level of one track at a time too.

    Returns:
        What measures the level, and gives it as a results file holds it.

    Raises:
        Disagreement: If the systems do not give the same embeddings for the first batch.
        RuntimeError: If ONNX Runtime does not run with the provider it was asked for.
        SystemExit: With a message, if all the files together do not give the patches of a
            pass.
    """
    _say("Checking the systems of the network alone...")
    longest_first = sorted(files, key=lambda file: file.seconds, reverse=True)
    try:
        patches, used = prepare_patches(
            [file.path for file in longest_first], _PASS_BATCHES * BATCH_SIZE
        )
    except ValueError as error:
        sys.exit(f"the network level cannot be measured with this audio: {error}")
    sources = [file for file in longest_first if file.path in used]
    batches = full_batches(patches, BATCH_SIZE)
    _say("Tuning the threads of the network alone...")
    with ExitStack() as processes:

        def sample(system: str, settings: Mapping[str, int]) -> Callable[[], Sample]:
            if system == ESSENTIA:
                process = EssentiaProcess(essentia_graph, settings["threads"])
                return partial(processes.enter_context(closing(process)).measure, batches)
            return partial(measure, onnxruntime_cpu(onnx, settings["threads"]).embed, batches)

        tuning = tune(_NETWORK_SWEEP, sample, rng)
    use_essentia_threads(tuning.chosen[ESSENTIA]["threads"])
    systems = network_systems(
        onnx, essentia_graph, onnxruntime_threads=tuning.chosen[ONNXRUNTIME_CPU]["threads"]
    )
    differences = largest_differences(systems, batches[0])
    refuse_disagreement(differences)

    def measured() -> dict[str, Any]:
        _say("Measuring the network alone...")
        rounds = measure_rounds(
            {system.name: partial(measure, system.embed, batches) for system in systems},
            limits,
            rng,
        )
        return network_record(
            files=sources,
            patches=len(patches),
            batch_size=BATCH_SIZE,
            settings={system.name: system.settings for system in systems},
            differences=differences,
            difference_limit=AGREEMENT_LIMIT,
            limits=asdict(limits),
            rounds=rounds,
            tuning=tuning,
        )

    return measured


def track_level(
    files: Sequence[AudioFile], essentia_graph: Path, limits: Limits, rng: random.Random
) -> Callable[[], dict[str, Any]]:
    """Load this package and Essentia, see that they agree, and give what times them.

    Every file given is in a pass, in the order given. Both systems are in this process and
    are loaded before anything is timed: Essentia when the systems are made, this package
    when its vectors are made for the cosines.

    The cosines are taken twice. Whether the two systems compute the same thing is decided
    with Essentia's loader as it is by default, which is not what is timed and is loaded
    here for this alone. The faster setting that is timed moves Essentia's own vectors by
    an amount that depends on the audio, so its cosines can be higher or lower than those
    of the default: they are kept for the results, and refused only when they are far too
    low for the same model and file.

    Returns:
        What measures the level, and gives it as a results file holds it. A failure of this
        package to analyse a file is a `RuntimeError` of that.

    Raises:
        Disagreement: If the two systems' vectors of a file are too far apart.
    """
    _say("Checking the systems of one track at a time...")
    paths = [file.path for file in files]
    systems = track_systems(essentia_graph)
    _, essentia = systems
    by_default = essentia_vectors(essentia_graph, resample_quality=ESSENTIA_DEFAULT_QUALITY)
    checked = CosineCheck(ESSENTIA_DEFAULT_QUALITY, COSINE_LIMIT, track_cosines(files, by_default))
    timed = CosineCheck(
        ESSENTIA_TIMED_QUALITY, TIMED_COSINE_LIMIT, track_cosines(files, essentia.analyze)
    )
    for check in (checked, timed):
        refuse_low_cosines(
            check.cosines, limit=check.limit, resample_quality=check.resample_quality
        )

    def measured() -> dict[str, Any]:
        _say("Measuring one track at a time...")
        rounds = measure_rounds(
            {system.name: partial(measure_tracks, system.analyze, paths) for system in systems},
            limits,
            rng,
        )
        return track_record(
            files=files,
            settings={system.name: system.settings for system in systems},
            checked=checked,
            timed=timed,
            limits=asdict(limits),
            rounds=rounds,
        )

    return measured


def bulk_level(
    files: Sequence[AudioFile], essentia_graph: Path, limits: Limits, rng: random.Random
) -> dict[str, Any]:
    """Measure this package and Essentia on all the files at once, each tuned first.

    Every sample, of the tuning as of the rounds after it, is one child process: this script
    again, started with the interpreter that runs it, which analyses all the files and ends.

    Returns:
        The level as a results file holds it, its tuning too.

    Raises:
        RuntimeError: If a child fails, which it also does when a track gets no vector.
    """
    _say("Measuring in bulk...")
    paths = [file.path for file in files]

    def child(system: str, settings: Mapping[str, int]) -> Callable[[], Sample]:
        arguments = bulk_child_arguments(
            sys.executable,
            Path(__file__).resolve(),
            system=system,
            count=settings["workers"] if system == PACKAGE else settings["processes"],
            threads=settings.get("threads", 0),
            essentia_graph=essentia_graph,
            files=paths,
        )
        return partial(take_sample, partial(run_child, arguments))

    tuning = tune(_BULK_SWEEP, child, rng)
    chosen = tuning.chosen
    rounds = measure_rounds(
        {system: child(system, settings) for system, settings in chosen.items()}, limits, rng
    )
    return bulk_record(
        files=files,
        settings={
            PACKAGE: package_settings(workers=chosen[PACKAGE]["workers"]),
            ESSENTIA: essentia_settings(
                essentia_graph,
                processes=chosen[ESSENTIA]["processes"],
                threads=chosen[ESSENTIA]["threads"],
            ),
        },
        limits=asdict(limits),
        rounds=rounds,
        tuning=tuning,
    )


def tune(
    points: Mapping[str, Sequence[Mapping[str, int]]],
    sample: Callable[[str, Mapping[str, int]], Callable[[], Sample]],
    rng: random.Random,
) -> Tuning:
    """Measure every point of every system in the same rounds, and choose each system's best.

    A point is a value for each of the settings of a system. Every point is measured as a
    system of its own, under a name made of the system's and the values of the point, in
    one round to warm up and three that are kept. Each system's best point is the one whose
    kept samples have the lowest median of wall seconds.

    Args:
        points: The points to try of each system, by its name.
        sample: Gives what takes one sample of a system at a point.
        rng: Decides the order of every round.
    """
    tried = {
        system: {
            "-".join([system, *map(str, settings.values())]): settings for settings in of_system
        }
        for system, of_system in points.items()
    }
    limits = Limits(_SWEEP_WARM_UP, _SWEEP_ROUNDS)
    rounds = measure_rounds(
        {
            name: sample(system, settings)
            for system, of_system in tried.items()
            for name, settings in of_system.items()
        },
        limits,
        rng,
    )
    chosen = {
        system: of_system[best_point({name: rounds.samples[name] for name in of_system})]
        for system, of_system in tried.items()
    }
    return Tuning(tried, asdict(limits), rounds, chosen)


def measure_rounds(
    systems: Mapping[str, Callable[[], Sample]], limits: Limits, rng: random.Random
) -> Rounds[Sample]:
    """Measure the systems of a level in the rounds its limits give, whatever the times are."""
    return run_rounds(systems, limits.rounds, rng, warm_up=limits.warm_up)


def _pinned_weights() -> tuple[str, str]:
    """Give the name of the file of this package's weights, and the hash the package pins."""
    from mlx_music_similarity.methods import DiscogsEffnet

    (weights,) = DiscogsEffnet().assets
    return weights.name, weights.sha256


def _now() -> datetime:
    """Give the time it is, with the offset of the time zone of the machine from UTC."""
    return datetime.now().astimezone()


def _say(text: str) -> None:
    """Tell whoever watches the run how far it is, apart from what the run puts out."""
    print(text, file=sys.stderr, flush=True)


def _round_count(text: str) -> int:
    """Read a number of rounds from an argument, and refuse one that cannot be measured.

    Raises:
        argparse.ArgumentTypeError: If it is not a whole number, or is under 2.
    """
    try:
        count = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if count < _FEWEST_ROUNDS:
        raise argparse.ArgumentTypeError(
            f"{count} is too few: the interval of a median needs {_FEWEST_ROUNDS} rounds or more"
        )
    return count


def _parser() -> argparse.ArgumentParser:
    """Give the parser of the arguments of the script."""
    parser = argparse.ArgumentParser(
        description="Measure this package beside the other ways of running the same model."
    )
    parser.add_argument("--onnx", type=Path, help="MTG's ONNX file of the model")
    parser.add_argument(
        "--essentia-graph",
        type=Path,
        help="MTG's TensorFlow graph of the model for batches of 64, which Essentia loads",
    )
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument(
        "--audio",
        type=Path,
        help="the folder of the generated audio files; those not there yet are written",
    )
    audio.add_argument(
        "--tracks",
        type=Path,
        help="a folder of real tracks to measure with in place of the generated files",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=_LEVELS,
        default=list(_LEVELS),
        help="the levels to measure (default: all of them)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="decides the order of every round (default: 0)"
    )
    parser.add_argument(
        "--rounds",
        type=_round_count,
        default=_ROUNDS,
        help=f"the rounds to keep at every level, 2 or more (default: {_ROUNDS}); "
        "fewer make a trial run",
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="the results file to write (default: one named after the day and the machine, "
        "in the folder results beside this script)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="write the results file also when there is one of that name already",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        metavar="RESULTS",
        help="print the summary of this results file again, and measure nothing",
    )
    return parser


if __name__ == "__main__":
    main()
