"""How the script puts a measurement together: its rounds, its levels and its mark of a trial.

Nothing is measured, no model is loaded, no program or process is started, and no clock or
counter of the machine is read. The systems are stand-ins that keep what they were given, and
where the script makes its systems, starts a child process, takes a sample, or asks what time
it is or what the machine is, the name it calls for that is replaced by a stand-in. The limits
are a few rounds, and where the rule that ends a level has to work a precision out, the wall
seconds it is given are stated here.
"""

import json
import os
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from benchmarks._audio import AudioFile, default_set, file_name
from benchmarks._report import Tuning
from benchmarks._rounds import Rounds
from benchmarks._systems import (
    BULK_CHILD,
    ESSENTIA,
    ESSENTIA_THREADS,
    ONNXRUNTIME_CPU,
    PACKAGE,
    System,
    one_of_each_kind,
)
from benchmarks._timing import Sample
from benchmarks.run import (
    Limits,
    bulk_level,
    main,
    measure_rounds,
    network_level,
    one_at_a_time,
)

# Comparisons of floats that should agree but for rounding.
TOLERANCE = 1e-9

# Far more samples than a system is asked for in any run here. A stand-in fails past it, so
# that a level that does not end fails its test and does not hang.
MOST_SAMPLES = 100

# The limits of a level of one round to warm up and two kept.
TWO_ROUNDS = Limits(warm_up=1, rounds=2)


class Passes:
    """Stands in for a system of a level: it gives the samples stated, in turn and over again.

    Attributes:
        taken: How many samples it has given so far.
    """

    def __init__(self, walls: Sequence[float], cpus: Sequence[float] = (1.0,)) -> None:
        self.taken = 0
        self._walls = walls
        self._cpus = cpus

    def __call__(self) -> Sample:
        """Give the next sample: its wall seconds and its CPU seconds are the next of each."""
        assert self.taken < MOST_SAMPLES, "the level does not end"
        wall = self._walls[self.taken % len(self._walls)]
        cpu = self._cpus[self.taken % len(self._cpus)]
        self.taken += 1
        return Sample(wall, cpu, 0.0)


def audio_files(count: int) -> list[AudioFile]:
    """Give the records of so many files, each longer than the one before. None is there."""
    return [
        AudioFile(Path(name), "00" * 32, "mp3", 60.0 * number, name)
        for number in range(1, count + 1)
        for name in [f"file-{number}.mp3"]
    ]


# --- The rounds of a level ---


@pytest.mark.parametrize(
    "walls",
    [[1.0], [1.0, 1.2, 1.2, 1.0], [1.0, 2.0, 4.0, 8.0, 16.0]],
    ids=["steady", "close", "far apart"],
)
@pytest.mark.parametrize("kept", [2, 5, 7])
def test_a_level_keeps_the_rounds_its_limits_give_however_its_times_vary(
    walls: list[float], kept: int
) -> None:
    system = Passes(walls=walls)

    rounds = measure_rounds({"mlx": system}, Limits(1, kept), random.Random(0))

    assert len(rounds.samples["mlx"]) == kept
    assert len(rounds.orders) == kept


def test_the_warm_up_rounds_of_a_level_are_run_and_not_kept() -> None:
    system = Passes(walls=[1.0])

    rounds = measure_rounds({"mlx": system}, Limits(3, 5), random.Random(0))

    assert len(rounds.samples["mlx"]) == 5
    assert system.taken == 3 + 5


# --- The network level ---


def keeps_first(into: list[int]) -> Callable[[Sequence[int]], None]:
    """Give a stand-in for what embeds a batch: it keeps the first patch of every batch."""

    def embed(batch: Sequence[int]) -> None:
        into.append(batch[0])

    return embed


def a_second(timed: Callable[[], object], **readers: object) -> Sample:
    """Stand in for taking a sample: run what is timed, read nothing, and say it took a second."""
    timed()
    return Sample(1.0, 0.0, 0.0)


# What a stand-in for the tuning of the network level chooses: neither the fewest nor the
# most threads that are tried, and not the same for the two systems.
CHOSEN_THREADS = {ESSENTIA: {"threads": 6}, ONNXRUNTIME_CPU: {"threads": 4}}


def tuned(
    points: Mapping[str, Sequence[Mapping[str, int]]],
    sample: Callable[[str, Mapping[str, int]], Callable[[], Sample]],
    rng: random.Random,
) -> Tuning:
    """Stand in for the tuning: measure nothing, and choose the threads stated above."""
    return Tuning(
        tried={system: {} for system in points},
        limits={},
        rounds=Rounds({}, []),
        chosen=CHOSEN_THREADS,
    )


def ready_for_the_network_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put stand-ins where the network level makes its patches, checks and tunes.

    The patches are their own numbers, so a batch is known by its first patch. The tuning
    is `tuned`, and the threads it tells Essentia are undone after the test.
    """
    monkeypatch.setattr(
        "benchmarks.run.prepare_patches", lambda paths, count: (list(range(count)), list(paths))
    )
    monkeypatch.setattr("benchmarks.run.largest_differences", lambda systems, batch: {})
    monkeypatch.setattr("benchmarks.run.tune", tuned)
    monkeypatch.setenv(ESSENTIA_THREADS, "99")


def test_every_pass_of_the_network_level_starts_with_a_batch_ahead_of_those_that_are_timed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: dict[str, list[int]] = {"mlx": [], "other": []}
    systems = [System(name, {}, keeps_first(into)) for name, into in given.items()]
    # The stand-in goes where a pass takes its sample, and not where the level asks for a
    # pass: whether a batch is given ahead of the timed ones is then still up to the level.
    monkeypatch.setattr("benchmarks._timing.take_sample", a_second)
    ready_for_the_network_level(monkeypatch)
    monkeypatch.setattr("benchmarks.run.network_systems", lambda onnx, graph, **named: systems)
    measure_level = network_level(
        audio_files(2), Path("model.onnx"), Path("model.pb"), TWO_ROUNDS, random.Random(0)
    )

    measure_level()

    # A pass is ten batches of 64 patches, and the first of them once more before them. There
    # are three rounds, of which the first is to warm up.
    one_pass = [0, *range(0, 640, 64)]
    assert given == {"mlx": one_pass * 3, "other": one_pass * 3}


def test_the_network_level_is_tuned_over_the_threads_of_essentia_and_onnx_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tried: list[Mapping[str, Sequence[Mapping[str, int]]]] = []

    def tuning(
        points: Mapping[str, Sequence[Mapping[str, int]]],
        sample: Callable[[str, Mapping[str, int]], Callable[[], Sample]],
        rng: random.Random,
    ) -> Tuning:
        tried.append(points)
        return tuned(points, sample, rng)

    ready_for_the_network_level(monkeypatch)
    monkeypatch.setattr("benchmarks.run.tune", tuning)
    monkeypatch.setattr("benchmarks.run.network_systems", lambda onnx, graph, **named: [])

    network_level(
        audio_files(2), Path("model.onnx"), Path("model.pb"), TWO_ROUNDS, random.Random(0)
    )

    every_number = [{"threads": threads} for threads in (2, 4, 6, 8, 12, 16)]
    assert tried == [{ESSENTIA: every_number, ONNXRUNTIME_CPU: every_number}]


def test_the_network_level_runs_its_systems_with_the_threads_its_tuning_chose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[tuple[int, str | None]] = []

    def systems(onnx: Path, graph: Path, *, onnxruntime_threads: int) -> list[System]:
        # Essentia has to have been told its threads before it is loaded here.
        made.append((onnxruntime_threads, os.environ.get(ESSENTIA_THREADS)))
        return []

    ready_for_the_network_level(monkeypatch)
    monkeypatch.setattr("benchmarks.run.network_systems", systems)

    network_level(
        audio_files(2), Path("model.onnx"), Path("model.pb"), TWO_ROUNDS, random.Random(0)
    )

    assert made == [(4, "6")]


class Processes:
    """Stands in for the processes Essentia is tuned in, and keeps which of them are open.

    Attributes:
        open: The threads of every process that was started and not yet closed.
    """

    def __init__(self) -> None:
        self.open: list[int] = []

    def start(self, graph: Path, threads: int) -> "Processes.Process":
        """Stand in for starting a process: it is open from now on."""
        self.open.append(threads)
        return Processes.Process(self, threads)

    class Process:
        """One process that was started."""

        def __init__(self, processes: "Processes", threads: int) -> None:
            self._processes = processes
            self._threads = threads

        def measure(self, batches: object) -> Sample:
            return Sample(1.0, 0.0, 0.0)

        def close(self) -> None:
            self._processes.open.remove(self._threads)


def test_the_processes_essentia_is_tuned_in_are_closed_before_its_systems_are_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processes = Processes()
    open_then: list[list[int]] = []

    def tuning(
        points: Mapping[str, Sequence[Mapping[str, int]]],
        sample: Callable[[str, Mapping[str, int]], Callable[[], Sample]],
        rng: random.Random,
    ) -> Tuning:
        for system, of_system in points.items():
            for settings in of_system:
                sample(system, settings)()
        return tuned(points, sample, rng)

    def systems(onnx: Path, graph: Path, **named: object) -> list[System]:
        open_then.append(list(processes.open))
        return []

    ready_for_the_network_level(monkeypatch)
    monkeypatch.setattr("benchmarks.run.tune", tuning)
    monkeypatch.setattr("benchmarks.run.EssentiaProcess", processes.start)
    monkeypatch.setattr(
        "benchmarks.run.onnxruntime_cpu",
        lambda onnx, threads: System(ONNXRUNTIME_CPU, {}, lambda batch: None),
    )
    monkeypatch.setattr("benchmarks._timing.take_sample", a_second)
    monkeypatch.setattr("benchmarks.run.network_systems", systems)

    network_level(
        audio_files(2), Path("model.onnx"), Path("model.pb"), TWO_ROUNDS, random.Random(0)
    )

    assert open_then == [[]]


# --- The level of one track at a time ---


def test_one_file_of_every_kind_in_the_generated_set_is_measured_one_at_a_time() -> None:
    files = [
        AudioFile(Path(name), "00" * 32, name.rsplit(".", 1)[1], float(recipe.seconds), name)
        for recipe in default_set()
        for name in [file_name(recipe)]
    ]

    chosen = one_at_a_time(files, real_tracks=False)

    # The set has four files of each of its six kinds.
    assert len(files) == 24
    assert chosen == one_of_each_kind(files)
    assert len(chosen) == 6


# --- The bulk level ---

# The number, and the threads, each system is fastest with in the stand-in below. Neither
# is the first point that is tried, and they are not the same. This package has no threads.
FASTEST_WITH = {PACKAGE: (4, 0), ESSENTIA: (6, 2)}

# How many child processes the tuning starts: four numbers of workers of this package, and
# six numbers of processes and threads of Essentia, each in one round to warm up and three
# that are kept.
TUNING = (4 + 6) * 4


class Children:
    """Stands in for the child processes of the bulk level, and for what times one of them.

    No process is started. A child that would have been is kept as the system, the number
    and the threads it was told to run with. Its sample has one wall second, and one more for
    every step its number and its threads are away from those its system is fastest with.

    Attributes:
        started: The system, the number and the threads of every child, in the order they
            were started.
    """

    def __init__(self) -> None:
        self.started: list[tuple[str, int, int]] = []

    def run(self, arguments: Sequence[str]) -> None:
        """Stand in for running a child: keep what its arguments tell it to run."""
        marker = arguments.index(BULK_CHILD)
        system, count, threads = arguments[marker + 1 : marker + 4]
        self.started.append((system, int(count), int(threads)))

    def sample(self, timed: Callable[[], object]) -> Sample:
        """Stand in for taking a sample: run what is timed, and state what it took."""
        assert len(self.started) < MOST_SAMPLES, "the level does not end"
        timed()
        system, count, threads = self.started[-1]
        fastest_count, fastest_threads = FASTEST_WITH[system]
        return Sample(1.0 + abs(count - fastest_count) + abs(threads - fastest_threads), 0.0, 0.0)


def test_the_rounds_of_the_bulk_level_run_each_system_with_the_number_its_tuning_chose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    children = Children()
    monkeypatch.setattr("benchmarks.run.run_child", children.run)
    monkeypatch.setattr("benchmarks.run.take_sample", children.sample)
    # Essentia is not installed where the tests run, so its settings cannot name its version.
    monkeypatch.setattr(
        "benchmarks.run.essentia_settings",
        lambda graph, *, processes, threads: {"processes": processes, "threads": threads},
    )

    bulk_level(audio_files(2), Path("model.pb"), TWO_ROUNDS, random.Random(0))

    # After the tuning there are three rounds of the two systems.
    assert Counter(children.started[TUNING:]) == {(PACKAGE, 4, 0): 3, (ESSENTIA, 6, 2): 3}


# --- The mark of a trial ---


def no_program(arguments: Sequence[str]) -> str:
    """Stand in for running a program on a machine that does not have it."""
    raise FileNotFoundError(arguments[0])


@pytest.mark.parametrize(
    ("limits", "trial"),
    [
        (["--rounds", "99"], True),
        (["--rounds", "100"], False),
        (["--rounds", "150"], False),
        ([], False),
    ],
    ids=["fewer rounds", "as many rounds", "more rounds", "the limits of a full run"],
)
def test_a_run_whose_limits_were_lowered_is_recorded_as_a_trial(
    limits: list[str], trial: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("benchmarks.run.run_program", no_program)
    monkeypatch.setattr("benchmarks.run._now", lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
    monkeypatch.setattr("benchmarks.run.describe_folder", lambda folder: audio_files(2))
    monkeypatch.setattr("benchmarks.run.measured_levels", lambda *given, **named: {})
    model = tmp_path / "model"
    model.write_bytes(b"not a model")
    results = tmp_path / "results.json"

    main(
        [
            *("--onnx", str(model), "--essentia-graph", str(model)),
            *("--tracks", str(tmp_path), "--results", str(results)),
            *limits,
        ]
    )

    assert json.loads(results.read_text(encoding="utf-8"))["run"]["trial"] is trial


# --- The limits of a full run ---


def limits_of_a_full_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Limits:
    """Run the script as a full run is started, and give the limits its levels are measured to."""
    given: list[Limits] = []

    def measured_levels(
        options: object, files: object, limits: Limits, **named: object
    ) -> dict[str, object]:
        given.append(limits)
        return {}

    monkeypatch.setattr("benchmarks.run.run_program", no_program)
    monkeypatch.setattr("benchmarks.run._now", lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
    monkeypatch.setattr("benchmarks.run.describe_folder", lambda folder: audio_files(2))
    monkeypatch.setattr("benchmarks.run.measured_levels", measured_levels)
    model = tmp_path / "model"
    model.write_bytes(b"not a model")

    main(
        [
            *("--onnx", str(model), "--essentia-graph", str(model)),
            *("--tracks", str(tmp_path), "--results", str(tmp_path / "results.json")),
        ]
    )

    (limits,) = given
    return limits


def test_a_full_run_warms_every_level_up_with_three_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert limits_of_a_full_run(tmp_path, monkeypatch).warm_up == 3


def test_a_full_run_keeps_100_rounds_of_every_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert limits_of_a_full_run(tmp_path, monkeypatch).rounds == 100
