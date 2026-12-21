"""The results file of the benchmark, and the summary that is printed from it.

No program is run, no clock is read and nothing is measured. What runs a system program is a
stand-in that gives sample text, the times of a run are stated, and the samples are a few
numbers written out here, chosen so that their medians and the ratios between them can be
seen without working anything out. The documents the summary is made from are written out by
hand too: the summary may use nothing but what a results file holds.
"""

import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any

import pytest

from benchmarks._audio import AudioFile
from benchmarks._report import (
    FORMAT,
    CosineCheck,
    Tuning,
    bulk_record,
    document,
    environment,
    network_record,
    on_mains_power,
    patches_per_second,
    results_name,
    seconds_per_track,
    summary,
    track_record,
    tracks_per_second,
)
from benchmarks._rounds import Rounds
from benchmarks._stats import block_length
from benchmarks._timing import Sample

# Comparisons of floats that should agree but for rounding.
TOLERANCE = 1e-9

# When the run of a document started and ended, an hour apart and an hour ahead of UTC.
STARTED = datetime(2026, 12, 3, 14, 5, 6, tzinfo=timezone(timedelta(hours=1)))
ENDED = STARTED + timedelta(hours=1)

# What the system programs write, in the form they have on a Mac. `sysctl` is asked for one
# value at a time and writes that value alone.
SYSCTL = {
    "hw.model": "Mac16,8\n",
    "machdep.cpu.brand_string": "Apple M4 Pro\n",
    "hw.perflevel0.physicalcpu": "8\n",
    "hw.perflevel1.physicalcpu": "4\n",
    "hw.memsize": "25769803776\n",
    "kern.osproductversion": "27.2.1\n",
}
PMSET_ON_MAINS = (
    "Now drawing from 'AC Power'\n"
    " -InternalBattery-0 (id=1234567)\t100%; charged; 0:00 remaining present: true\n"
)
PMSET_ON_BATTERY = (
    "Now drawing from 'Battery Power'\n"
    " -InternalBattery-0 (id=1234567)\t83%; discharging; 4:12 remaining present: true\n"
)
FFMPEG = (
    "ffmpeg version 9.1 Copyright (c) 2000-2026 the FFmpeg developers\n"
    "built with Apple clang version 21.0.0\n"
    "configuration: --prefix=/opt/example/ffmpeg --enable-shared\n"
)

# Where the repository of the benchmark is taken to be, what git writes there for the commit
# that is checked out, and what it writes of a working tree with a changed and a new file.
REPOSITORY = Path("/somewhere/the-benchmark")
COMMIT = "0123456789abcdef0123456789abcdef01234567"
GIT: Mapping[tuple[str, ...], str] = {
    ("rev-parse", "HEAD"): COMMIT + "\n",
    ("status", "--porcelain"): "",
}
CHANGES = " M benchmarks/run.py\n?? notes.txt\n"

# The versions of the packages that are installed where a run is made.
VERSIONS = {
    "mlx-music-similarity": "0.1.0",
    "mlx": "0.30.0",
    "essentia-tensorflow": "2.1b6.dev1389",
    "onnxruntime": "1.32.0",
    "numpy": "2.3.0",
}

# The file of the weights and the hash the package pins for it.
WEIGHTS = ("weights.safetensors", "ab" * 32)

# The limits of a full run, and those of a level of three rounds after three to warm up.
LIMITS = {"warm_up": 3, "rounds": 100}
THREE_ROUNDS = {"warm_up": 3, "rounds": 3}

# What the settings of Essentia in a hand-written document say of its threads.
THREADS = {"threads": 8, "threads_note": "set by TF_NUM_INTRAOP_THREADS"}

# The wall seconds of three rounds whose median, 0.1, is known to within a quarter of it:
# the interval of the median runs from the lowest of them to the highest.
SPREAD = [0.08, 0.1, 0.125]

# The wall seconds of six rounds of two systems that are ahead of each other in turn.
IN_TURN = ([1.0, 2.0, 1.0, 2.0, 1.0, 2.0], [2.0, 1.0, 2.0, 1.0, 2.0, 1.0])

# The environment of a hand-written document, as a results file holds it.
ENVIRONMENT: dict[str, Any] = {
    "machine_model": "Mac16,8",
    "chip": "Apple M4 Pro",
    "performance_cores": 8,
    "efficiency_cores": 4,
    "memory_bytes": 24 * 2**30,
    "os_version": "27.2.1",
    "python_version": "3.14.0",
    "packages": VERSIONS,
    "ffmpeg": "ffmpeg version 9.1 Copyright (c) 2000-2026 the FFmpeg developers",
    "weights": {"name": "weights.safetensors", "sha256": "ab" * 32},
    "onnx": {"name": "model.onnx", "sha256": "cd" * 32},
    "essentia_graph": {"name": "model.pb", "sha256": "ef" * 32},
    "on_mains_power": True,
    "commit": COMMIT,
    "uncommitted_changes": False,
}

# How every statement of a summary made on that environment begins.
ON_THE_MACHINE = "- On an Apple M4 Pro (Mac16,8), "


def programs(
    *,
    sysctl: Mapping[str, str] = SYSCTL,
    pmset: str = PMSET_ON_MAINS,
    ffmpeg: str = FFMPEG,
    git: Mapping[tuple[str, ...], str] = GIT,
) -> Callable[[Sequence[str]], str]:
    """Stand in for what runs a system program: give the sample text of the program asked for.

    Asked for a value that is not given here, `sysctl` fails as the program does. So does
    `git`, asked for something that is not given here or sent to another folder than the
    repository. A program other than these four is not there to be run.
    """
    outputs = {("pmset", "-g", "batt"): pmset, ("ffmpeg", "-version"): ffmpeg}

    def run(arguments: Sequence[str]) -> str:
        if tuple(arguments[:2]) == ("sysctl", "-n"):
            if arguments[2] not in sysctl:
                raise subprocess.CalledProcessError(1, arguments)
            return sysctl[arguments[2]]
        if arguments[0] == "git":
            if tuple(arguments[1:3]) != ("-C", str(REPOSITORY)) or tuple(arguments[3:]) not in git:
                raise subprocess.CalledProcessError(128, arguments)
            return git[tuple(arguments[3:])]
        if tuple(arguments) not in outputs:
            raise FileNotFoundError(arguments[0])
        return outputs[tuple(arguments)]

    return run


def installed(versions: Mapping[str, str] = VERSIONS) -> Callable[[str], str]:
    """Stand in for what gives the version of an installed package."""

    def version(name: str) -> str:
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    return version


def model_files(folder: Path) -> dict[str, Path]:
    """Write two small files to stand for the two model files, and give them by argument."""
    onnx = folder / "model.onnx"
    graph = folder / "model.pb"
    onnx.write_bytes(b"the ONNX model")
    graph.write_bytes(b"the graph")
    return {"onnx": onnx, "essentia_graph": graph}


def read_environment(
    folder: Path,
    *,
    run: Callable[[Sequence[str]], str] | None = None,
    version: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Give the environment as it is recorded from the stand-ins, or from those given."""
    return environment(
        run or programs(),
        version or installed(),
        python="3.14.0",
        weights=WEIGHTS,
        repository=REPOSITORY,
        **model_files(folder),
    )


def rounds_of(walls: Mapping[str, Sequence[float]]) -> Rounds[Sample]:
    """Give kept rounds with the wall seconds stated, each round in the order of the names.

    The CPU seconds of a sample are twice its wall seconds, and those of the rest of the
    machine half of them, so that the three can be told apart.
    """
    samples = {
        name: [Sample(wall, 2 * wall, wall / 2) for wall in of_system]
        for name, of_system in walls.items()
    }
    count = len(next(iter(walls.values())))
    return Rounds(samples, [tuple(walls)] * count)


def built_document(folder: Path) -> dict[str, Any]:
    """Give a document made by the builders from inputs that all lie under absolute paths.

    Its audio is two real tracks, which go by the labels they were given and not by the
    names of their files.
    """
    music = Path("/Users/someone/music")
    files = [
        AudioFile(music / "A Song.mp3", "12" * 32, "mp3", 61.5, "track-01.mp3"),
        AudioFile(music / "Another Song.m4a", "34" * 32, "m4a", 240.0, "track-02.m4a"),
    ]
    settings: dict[str, dict[str, object]] = {
        "mlx": {"library": "this"},
        "essentia": {"graph": "model.pb", "processes": 2, **THREADS},
    }
    rounds = rounds_of({"mlx": [1.0, 1.5], "essentia": [2.0, 2.5]})
    levels = {
        "network": network_record(
            files=files[:1],
            patches=640,
            batch_size=64,
            settings=settings,
            differences={"essentia": 2e-6},
            difference_limit=1e-3,
            limits=LIMITS,
            rounds=rounds,
            tuning=Tuning(
                tried={"essentia": {"essentia-2": {"threads": 2}, "essentia-8": {"threads": 8}}},
                limits=THREE_ROUNDS,
                rounds=rounds_of({"essentia-2": [0.4, 0.4], "essentia-8": [0.2, 0.2]}),
                chosen={"essentia": {"threads": 8}},
            ),
        ),
        "track": track_record(
            files=files,
            settings=settings,
            checked=CosineCheck(1, 0.95, {"track-01.mp3": 0.996, "track-02.m4a": 0.997}),
            timed=CosineCheck(4, 0.9, {"track-01.mp3": 0.951, "track-02.m4a": 0.994}),
            limits=LIMITS,
            rounds=rounds,
        ),
        "bulk": bulk_record(
            files=files,
            settings=settings,
            limits=LIMITS,
            rounds=rounds,
            tuning=Tuning(
                tried={
                    "mlx": {"mlx-1": {"workers": 1}, "mlx-2": {"workers": 2}},
                    "essentia": {"essentia-1-4": {"processes": 1, "threads": 4}},
                },
                limits=THREE_ROUNDS,
                rounds=rounds_of(
                    {"mlx-1": [4.0, 4.0], "mlx-2": [2.0, 2.0], "essentia-1-4": [8.0, 8.0]}
                ),
                chosen={"mlx": {"workers": 2}, "essentia": {"processes": 1, "threads": 4}},
            ),
        ),
    }
    return document(
        started=STARTED,
        ended=ENDED,
        seed=7,
        limits=LIMITS,
        trial=False,
        environment=read_environment(folder),
        real_tracks=True,
        audio=files,
        levels=levels,
    )


def passes(walls: Sequence[float], rests: Sequence[float] | None = None) -> list[dict[str, float]]:
    """Write out the samples of a system as a results file holds them.

    Args:
        walls: The wall seconds of each sample.
        rests: The CPU seconds of the rest of the machine during each: none, if not given.
    """
    rests = [0.0] * len(walls) if rests is None else rests
    return [
        {"wall_seconds": wall, "cpu_seconds": wall, "rest_cpu_seconds": rest}
        for wall, rest in zip(walls, rests, strict=True)
    ]


def a_level(
    name: str,
    walls: Mapping[str, Sequence[float]],
    *,
    limits: Mapping[str, float] = LIMITS,
    files: int = 4,
    samples: Mapping[str, list[dict[str, float]]] | None = None,
    block: int | None = None,
) -> dict[str, Any]:
    """Write out a level as a results file holds it, with the wall seconds stated.

    Args:
        name: Which of the three levels it is.
        walls: The wall seconds of the samples of each system.
        limits: The limits the level was measured to.
        files: How many audio files the level has: four, if not given.
        samples: The samples of each system written out in full, in place of `walls`.
        block: The length of the blocks of its bootstrap: the one the rule takes for its
            number of rounds, if not given.
    """
    systems = samples or {system: passes(of_system) for system, of_system in walls.items()}
    count = len(next(iter(systems.values())))
    level: dict[str, Any] = {
        "files": [f"file-{number}.mp3" for number in range(files)],
        "settings": {system: dict(THREADS) if system == "essentia" else {} for system in systems},
        "limits": dict(limits),
        "samples": systems,
        "orders": [list(systems)] * count,
        "bootstrap_block": block_length(count) if block is None else block,
    }
    others = list(systems)[1:]
    if name == "network":
        level |= {
            "patches": 640,
            "batch_size": 64,
            "agreement": {"largest_difference": dict.fromkeys(others, 2e-6), "limit": 1e-3},
            "sweep": {
                "tried": {
                    "essentia": [
                        {"settings": {"threads": 4}, "samples": "essentia-4"},
                        {"settings": {"threads": 8}, "samples": "essentia-8"},
                    ],
                },
                "limits": dict(THREE_ROUNDS),
                "samples": {
                    "essentia-4": passes([0.1, 0.1, 0.1]),
                    "essentia-8": passes([0.2, 0.2, 0.2]),
                },
                "orders": [["essentia-4", "essentia-8"]] * 3,
                "chosen": {"essentia": {"threads": 4}},
            },
        }
    if name == "track":
        level["agreement"] = {
            "cosine": {
                "default_quality": {
                    "resample_quality": 1,
                    "limit": 0.95,
                    "files": {"file-0.mp3": 0.996, "file-1.mp3": 0.99},
                },
                "timed_quality": {
                    "resample_quality": 4,
                    "limit": 0.9,
                    "files": {"file-0.mp3": 0.994, "file-1.mp3": 0.95},
                },
            }
        }
    if name == "bulk":
        level["sweep"] = {
            "tried": {
                "mlx": [
                    {"settings": {"workers": 1}, "samples": "mlx-1"},
                    {"settings": {"workers": 2}, "samples": "mlx-2"},
                ],
                "essentia": [
                    {"settings": {"processes": 4, "threads": 3}, "samples": "essentia-4-3"}
                ],
            },
            "limits": dict(THREE_ROUNDS),
            "samples": {
                "mlx-1": passes([4.0, 4.0, 4.0]),
                "mlx-2": passes([2.0, 2.0, 2.0]),
                "essentia-4-3": passes([8.0, 8.0, 8.0]),
            },
            "orders": [["mlx-1", "mlx-2", "essentia-4-3"]] * 3,
            "chosen": {"mlx": {"workers": 2}, "essentia": {"processes": 4, "threads": 3}},
        }
    return level


def a_document(
    levels: Mapping[str, dict[str, Any]],
    *,
    changed: Mapping[str, Any] | None = None,
    trial: bool = False,
    real_tracks: bool = False,
) -> dict[str, Any]:
    """Write out a document as a results file holds it.

    Args:
        levels: The levels that were measured, by their names.
        changed: The fields of the environment that are not as `ENVIRONMENT` has them.
        trial: Whether the run was a trial.
        real_tracks: Whether the audio was a folder of real tracks.
    """
    return {
        "format": FORMAT,
        "started": "2026-12-03T14:05:06+01:00",
        "ended": "2026-12-03T15:05:06+01:00",
        "run": {"seed": 0, "limits": dict(LIMITS), "levels": list(levels), "trial": trial},
        "environment": {**ENVIRONMENT, **(changed or {})},
        "audio": {
            "real_tracks": real_tracks,
            "files": [
                {"name": "file-0.mp3", "sha256": "12" * 32, "format": "mp3", "seconds": 120.0},
                {"name": "file-1.mp3", "sha256": "34" * 32, "format": "mp3", "seconds": 240.0},
            ],
        },
        "levels": dict(levels),
    }


def network_of(walls: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """Write out a document of the network level alone, with the wall seconds stated."""
    return a_document({"network": a_level("network", walls)})


def section(text: str, title: str) -> str:
    """Give the part of a summary under the heading with this title, up to the next heading."""
    _, found, rest = text.partition(f"\n## {title}\n")
    assert found, f"the summary has no section {title!r}"
    return rest.partition("\n## ")[0]


def cells(text: str, system: str) -> list[str]:
    """Give the cells of the row a table of a summary has for a system."""
    (row,) = [line for line in text.splitlines() if line.startswith(f"| {system} ")]
    return [cell.strip() for cell in row.strip("|").split("|")]


def statements(text: str) -> list[str]:
    """Give the lines of a summary that compare two systems."""
    return [line for line in text.splitlines() if "times as fast" in line]


def keys_of(value: object) -> set[str]:
    """Give every key that is used anywhere inside a document."""
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in keys_of(item)}
    if isinstance(value, list):
        return {key for item in value for key in keys_of(item)}
    return set()


def strings_of(value: object) -> list[str]:
    """Give every string that is anywhere inside a document, the keys too."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for pair in value.items() for item in pair for text in strings_of(item)]
    if isinstance(value, list):
        return [text for item in value for text in strings_of(item)]
    return []


# What a results file holds.


def test_a_level_holds_every_sample_of_every_system_in_the_order_of_the_rounds(
    tmp_path: Path,
) -> None:
    level = built_document(tmp_path)["levels"]["network"]

    assert level["samples"] == {
        "mlx": [
            {"wall_seconds": 1.0, "cpu_seconds": 2.0, "rest_cpu_seconds": 0.5},
            {"wall_seconds": 1.5, "cpu_seconds": 3.0, "rest_cpu_seconds": 0.75},
        ],
        "essentia": [
            {"wall_seconds": 2.0, "cpu_seconds": 4.0, "rest_cpu_seconds": 1.0},
            {"wall_seconds": 2.5, "cpu_seconds": 5.0, "rest_cpu_seconds": 1.25},
        ],
    }


def test_a_level_holds_the_order_every_round_ran_in(tmp_path: Path) -> None:
    level = built_document(tmp_path)["levels"]["track"]

    assert level["orders"] == [["mlx", "essentia"], ["mlx", "essentia"]]


def test_a_level_holds_its_files_its_settings_its_check_and_its_limits(tmp_path: Path) -> None:
    levels = built_document(tmp_path)["levels"]

    assert levels["network"]["files"] == ["track-01.mp3"]
    assert levels["track"]["files"] == ["track-01.mp3", "track-02.m4a"]
    assert levels["bulk"]["files"] == ["track-01.mp3", "track-02.m4a"]
    assert levels["network"]["patches"] == 640
    assert levels["network"]["batch_size"] == 64
    assert levels["network"]["settings"]["essentia"] == {
        "graph": "model.pb",
        "processes": 2,
        **THREADS,
    }
    assert levels["network"]["agreement"] == {
        "largest_difference": {"essentia": 2e-6},
        "limit": 1e-3,
    }
    assert levels["bulk"]["limits"] == LIMITS


def test_the_track_level_holds_the_cosines_at_both_settings_of_essentias_loader(
    tmp_path: Path,
) -> None:
    agreement = built_document(tmp_path)["levels"]["track"]["agreement"]

    assert agreement == {
        "cosine": {
            "default_quality": {
                "resample_quality": 1,
                "limit": 0.95,
                "files": {"track-01.mp3": 0.996, "track-02.m4a": 0.997},
            },
            "timed_quality": {
                "resample_quality": 4,
                "limit": 0.9,
                "files": {"track-01.mp3": 0.951, "track-02.m4a": 0.994},
            },
        }
    }


def test_the_bulk_level_holds_the_samples_of_its_tuning_and_what_was_chosen(
    tmp_path: Path,
) -> None:
    sweep = built_document(tmp_path)["levels"]["bulk"]["sweep"]

    assert sweep["tried"] == {
        "mlx": [
            {"settings": {"workers": 1}, "samples": "mlx-1"},
            {"settings": {"workers": 2}, "samples": "mlx-2"},
        ],
        "essentia": [{"settings": {"processes": 1, "threads": 4}, "samples": "essentia-1-4"}],
    }
    assert (
        sweep["samples"]["mlx-2"]
        == [{"wall_seconds": 2.0, "cpu_seconds": 4.0, "rest_cpu_seconds": 1.0}] * 2
    )
    assert sweep["orders"] == [["mlx-1", "mlx-2", "essentia-1-4"]] * 2
    assert sweep["limits"] == THREE_ROUNDS
    assert sweep["chosen"] == {"mlx": {"workers": 2}, "essentia": {"processes": 1, "threads": 4}}


def test_the_document_holds_when_the_run_was_made_and_what_it_was_run_with(
    tmp_path: Path,
) -> None:
    built = built_document(tmp_path)

    assert built["format"] == FORMAT
    assert built["started"] == "2026-12-03T14:05:06+01:00"
    assert built["ended"] == "2026-12-03T15:05:06+01:00"
    assert built["run"] == {
        "seed": 7,
        "limits": LIMITS,
        "levels": ["network", "track", "bulk"],
        "trial": False,
    }


def test_a_time_without_its_offset_from_utc_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="offset"):
        document(
            started=datetime(2026, 12, 3, 14, 5, 6),
            ended=ENDED,
            seed=0,
            limits=LIMITS,
            trial=False,
            environment={},
            real_tracks=False,
            audio=[],
            levels={},
        )


def test_every_audio_file_is_recorded_with_its_name_hash_format_and_duration(
    tmp_path: Path,
) -> None:
    audio = built_document(tmp_path)["audio"]

    assert audio == {
        "real_tracks": True,
        "files": [
            {"name": "track-01.mp3", "sha256": "12" * 32, "format": "mp3", "seconds": 61.5},
            {"name": "track-02.m4a", "sha256": "34" * 32, "format": "m4a", "seconds": 240.0},
        ],
    }


def test_a_document_reads_back_from_json_as_it_was_written(tmp_path: Path) -> None:
    built = built_document(tmp_path)

    assert json.loads(json.dumps(built, allow_nan=False)) == built


def test_nothing_worked_out_from_the_samples_is_stored(tmp_path: Path) -> None:
    derived = ("median", "interval", "ratio", "precision", "per_second", "per_track", "load")

    used = keys_of(built_document(tmp_path))

    assert not {key for key in used if any(word in key for word in derived)}


def test_no_folder_of_the_machine_is_in_the_document(tmp_path: Path) -> None:
    built = built_document(tmp_path)

    text = json.dumps(built)
    assert "someone" not in text
    assert "/Users" not in text
    assert str(tmp_path) not in text
    assert not [string for string in strings_of(built) if string.startswith("/")]


def test_no_name_of_a_real_track_is_in_the_document_or_its_summary(tmp_path: Path) -> None:
    built = built_document(tmp_path)

    assert "Song" not in json.dumps(built)
    assert "Song" not in summary(built)


def test_a_setting_that_is_a_path_is_recorded_by_its_name() -> None:
    level = track_record(
        files=[],
        settings={"essentia": {"graph": Path("/Users/someone/models/model.pb")}},
        checked=CosineCheck(1, 0.95, {}),
        timed=CosineCheck(4, 0.9, {}),
        limits=LIMITS,
        rounds=rounds_of({"essentia": [1.0]}),
    )

    assert level["settings"] == {"essentia": {"graph": "model.pb"}}


# The environment.


def test_the_environment_holds_the_machine_as_sysctl_gives_it(tmp_path: Path) -> None:
    found = read_environment(tmp_path)

    assert found["machine_model"] == "Mac16,8"
    assert found["chip"] == "Apple M4 Pro"
    assert found["performance_cores"] == 8
    assert found["efficiency_cores"] == 4
    assert found["memory_bytes"] == 25769803776
    assert found["os_version"] == "27.2.1"


def test_the_environment_holds_the_version_of_python_and_of_every_package(
    tmp_path: Path,
) -> None:
    found = read_environment(tmp_path)

    assert found["python_version"] == "3.14.0"
    assert found["packages"] == VERSIONS


def test_the_environment_holds_the_first_line_ffmpeg_writes_of_its_version(
    tmp_path: Path,
) -> None:
    found = read_environment(tmp_path)

    assert found["ffmpeg"] == "ffmpeg version 9.1 Copyright (c) 2000-2026 the FFmpeg developers"


def test_the_environment_holds_the_hashes_of_the_weights_and_of_the_model_files(
    tmp_path: Path,
) -> None:
    found = read_environment(tmp_path)

    assert found["weights"] == {"name": "weights.safetensors", "sha256": "ab" * 32}
    assert found["onnx"] == {
        "name": "model.onnx",
        "sha256": hashlib.sha256(b"the ONNX model").hexdigest(),
    }
    assert found["essentia_graph"] == {
        "name": "model.pb",
        "sha256": hashlib.sha256(b"the graph").hexdigest(),
    }


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (PMSET_ON_MAINS, True),
        (PMSET_ON_BATTERY, False),
        ("Now drawing from 'UPS Power'\n", None),
        ("", None),
    ],
)
def test_mains_power_is_read_from_the_source_pmset_names(
    written: str, expected: bool | None
) -> None:
    assert on_mains_power(written) is expected


def test_the_environment_holds_whether_the_machine_was_on_mains_power(tmp_path: Path) -> None:
    found = read_environment(tmp_path, run=programs(pmset=PMSET_ON_BATTERY))

    assert found["on_mains_power"] is False


def test_the_environment_holds_the_commit_of_the_repository_of_the_benchmark(
    tmp_path: Path,
) -> None:
    found = read_environment(tmp_path)

    assert found["commit"] == COMMIT


def test_a_working_tree_git_has_nothing_to_say_of_has_no_uncommitted_changes(
    tmp_path: Path,
) -> None:
    found = read_environment(tmp_path)

    assert found["uncommitted_changes"] is False


def test_a_working_tree_git_lists_files_of_has_uncommitted_changes(tmp_path: Path) -> None:
    changed = {**GIT, ("status", "--porcelain"): CHANGES}

    found = read_environment(tmp_path, run=programs(git=changed))

    assert found["uncommitted_changes"] is True


def test_the_commit_and_the_changes_are_null_where_git_cannot_read_them(tmp_path: Path) -> None:
    found = read_environment(tmp_path, run=programs(git={}))

    assert found["commit"] is None
    assert found["uncommitted_changes"] is None


def test_what_a_missing_program_would_have_given_is_null(tmp_path: Path) -> None:
    def no_program(arguments: Sequence[str]) -> str:
        raise FileNotFoundError(arguments[0])

    found = read_environment(tmp_path, run=no_program)

    assert found["machine_model"] is None
    assert found["memory_bytes"] is None
    assert found["ffmpeg"] is None
    assert found["on_mains_power"] is None
    assert found["commit"] is None
    assert found["uncommitted_changes"] is None


def test_a_value_sysctl_does_not_have_is_null_and_the_others_are_kept(tmp_path: Path) -> None:
    without_cores = {name: value for name, value in SYSCTL.items() if "perflevel" not in name}

    found = read_environment(tmp_path, run=programs(sysctl=without_cores))

    assert found["performance_cores"] is None
    assert found["efficiency_cores"] is None
    assert found["chip"] == "Apple M4 Pro"


def test_a_count_that_is_not_written_as_a_number_is_null(tmp_path: Path) -> None:
    found = read_environment(tmp_path, run=programs(sysctl={**SYSCTL, "hw.memsize": "a lot\n"}))

    assert found["memory_bytes"] is None


def test_a_package_that_is_not_installed_has_null_for_its_version(tmp_path: Path) -> None:
    without_essentia = {
        name: version for name, version in VERSIONS.items() if name != "essentia-tensorflow"
    }

    found = read_environment(tmp_path, version=installed(without_essentia))

    assert found["packages"] == {**VERSIONS, "essentia-tensorflow": None}


# The name of a results file.


def test_a_results_file_is_named_after_the_day_and_the_model_of_the_machine() -> None:
    assert results_name(STARTED, "Mac16,8") == "2026-12-03-mac16-8.json"


def test_a_results_file_of_a_machine_whose_model_is_not_known_says_so() -> None:
    assert results_name(STARTED, None) == "2026-12-03-unknown.json"


# The heading of the summary.


def test_the_heading_names_the_machine_the_day_the_power_and_the_versions() -> None:
    text = summary(network_of({"mlx": SPREAD}))

    assert text.splitlines()[0] == "# Benchmark on an Apple M4 Pro (Mac16,8), 2026-12-03"
    assert "- Power: on mains power" in text
    assert (
        "- Versions: Python 3.14.0, mlx-music-similarity 0.1.0, MLX 0.30.0, "
        "Essentia 2.1b6.dev1389, ONNX Runtime 1.32.0, NumPy 2.3.0" in text
    )


def systems_line(text: str) -> str:
    """Give the line of a heading that says which system is which."""
    (line,) = [line for line in text.splitlines() if line.startswith("- Systems: ")]
    return line


def test_the_heading_says_that_core_ml_was_held_to_the_cpu_and_the_gpu() -> None:
    level = a_level("network", {"mlx": SPREAD, "onnxruntime-coreml": SPREAD})
    level["settings"]["onnxruntime-coreml"]["providers"] = [
        ["CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}],
        "CPUExecutionProvider",
    ]

    line = systems_line(summary(a_document({"network": level})))

    assert line.endswith(
        "are ONNX Runtime on the CPU and through Core ML. Core ML was held to the CPU and the GPU."
    )


def test_the_heading_is_silent_on_what_core_ml_was_held_to_where_it_is_not_recorded() -> None:
    level = a_level("network", {"mlx": SPREAD, "onnxruntime-coreml": SPREAD})
    level["settings"]["onnxruntime-coreml"]["providers"] = [
        ["CoreMLExecutionProvider", {"ModelFormat": "MLProgram"}],
        "CPUExecutionProvider",
    ]

    line = systems_line(summary(a_document({"network": level})))

    assert line.endswith("are ONNX Runtime on the CPU and through Core ML.")


def test_the_heading_is_silent_on_what_core_ml_was_held_to_without_the_network_level() -> None:
    levels = {"track": a_level("track", {"mlx": SPREAD, "essentia": SPREAD})}

    line = systems_line(summary(a_document(levels)))

    assert line.endswith("are ONNX Runtime on the CPU and through Core ML.")


def test_the_heading_gives_the_commit_that_was_measured_by_its_first_seven_digits() -> None:
    text = summary(a_document({}))

    assert "- Commit: 0123456\n" in text


def test_the_heading_says_when_the_working_tree_had_uncommitted_changes() -> None:
    text = summary(a_document({}, changed={"uncommitted_changes": True}))

    assert "- Commit: 0123456, with uncommitted changes\n" in text


def test_the_heading_says_when_the_commit_is_not_known() -> None:
    text = summary(a_document({}, changed={"commit": None, "uncommitted_changes": None}))

    assert "- Commit: not known\n" in text


def test_a_machine_on_its_battery_is_said_to_be() -> None:
    text = summary(a_document({}, changed={"on_mains_power": False}))

    assert "- Power: on battery" in text


def test_a_field_that_is_null_reads_not_known() -> None:
    unknown = {
        "chip": None,
        "memory_bytes": None,
        "on_mains_power": None,
        "packages": {**VERSIONS, "numpy": None},
    }

    text = summary(a_document({}, changed=unknown))

    assert "on a machine whose chip is not known (Mac16,8)" in text
    assert "- Memory: not known" in text
    assert "- Power: not known" in text
    assert "NumPy not known" in text


def test_a_trial_run_is_marked_at_the_top() -> None:
    text = summary(a_document({}, trial=True))

    assert text.splitlines()[0] == "trial run: not for publication"


def test_a_full_run_is_not_marked_as_a_trial() -> None:
    assert "trial" not in summary(a_document({}))


def test_a_document_of_another_format_is_refused() -> None:
    with pytest.raises(ValueError, match="format"):
        summary({**a_document({}), "format": FORMAT + 1})


@pytest.mark.parametrize("earlier", [1, 2, 3, 4, 5, 6])
def test_a_document_of_an_earlier_format_is_refused(earlier: int) -> None:
    # The first format had the cosines at one setting of Essentia's loader, the second did
    # not have the commit, the third did not have the blocks of the bootstrap, the fourth
    # tuned one setting of a system at a time, the fifth did not tune the network level, and
    # the sixth ended a level once its medians were precise enough.
    with pytest.raises(ValueError, match=f"format {earlier}"):
        summary({**a_document({}), "format": earlier})


def test_the_summary_is_the_same_from_a_document_and_from_its_json(tmp_path: Path) -> None:
    built = built_document(tmp_path)

    assert summary(json.loads(json.dumps(built))) == summary(built)


# The unit of a level.


def test_patches_per_second_is_the_patches_of_a_pass_over_its_wall_seconds() -> None:
    assert patches_per_second(640, 0.2) == pytest.approx(3200.0, abs=1e-6)


def test_seconds_per_track_is_the_wall_seconds_of_a_pass_over_its_tracks() -> None:
    assert seconds_per_track(6, 1.5) == pytest.approx(0.25, abs=TOLERANCE)


def test_tracks_per_second_is_the_tracks_of_a_pass_over_its_wall_seconds() -> None:
    assert tracks_per_second(24, 3.0) == pytest.approx(8.0, abs=TOLERANCE)


# The table of a level.


@pytest.mark.parametrize(
    ("name", "title", "unit", "row"),
    [
        # 640 patches in 0.1 s, and in 0.125 s and 0.08 s at the ends of the interval.
        ("network", "Network alone", "patches per second", ["6,400", "5,120 to 8,000"]),
        # Four files in those times.
        ("track", "One track at a time", "seconds per track", ["0.025", "0.020 to 0.031"]),
        ("bulk", "Bulk", "tracks per second", ["40.00", "32.00 to 50.00"]),
    ],
)
def test_a_level_gives_every_median_and_its_interval_in_the_unit_of_the_level(
    name: str, title: str, unit: str, row: list[str]
) -> None:
    text = section(summary(a_document({name: a_level(name, {"mlx": SPREAD})})), title)

    assert unit in text
    assert cells(text, "mlx") == ["mlx", "3", *row, "25.00%"]


def test_a_level_holds_the_length_of_the_blocks_of_its_bootstrap() -> None:
    level = network_record(
        files=[],
        patches=640,
        batch_size=64,
        settings={},
        differences={},
        difference_limit=1e-3,
        limits=LIMITS,
        rounds=rounds_of({"mlx": [1.0] * 27}),
        tuning=Tuning(tried={}, limits=THREE_ROUNDS, rounds=rounds_of({"mlx": [1.0]}), chosen={}),
    )

    # The rule takes blocks of 3 rounds for 27 rounds.
    assert level["bootstrap_block"] == 3


def test_a_level_takes_its_intervals_in_blocks_of_the_length_its_record_gives() -> None:
    # Thirty rounds would be taken in blocks of 3. In blocks of 2, every block of these
    # rounds is a 1 and a 2, and every resample has a median of 1.5, which is 640 patches
    # in 1.5 s.
    level = a_level("network", {"mlx": [1.0, 2.0] * 15}, block=2)

    text = section(summary(a_document({"network": level})), "Network alone")

    assert cells(text, "mlx")[2:] == ["426.7", "426.7 to 426.7", "0.00%"]


def test_a_level_says_how_long_the_blocks_of_its_bootstrap_were() -> None:
    level = a_level("network", {"mlx": [1.0, 2.0] * 15}, block=2)

    text = section(summary(a_document({"network": level})), "Network alone")

    assert "the rounds in blocks of 2 rounds in a row" in text


def test_a_statement_takes_its_interval_in_blocks_of_the_length_the_record_gives() -> None:
    mlx, essentia = IN_TURN
    level = a_level("network", {"mlx": mlx, "essentia": essentia}, block=1)

    (statement,) = statements(summary(a_document({"network": level})))

    # In blocks of two rounds, both medians of every resample would be 1.5. Drawn one by one,
    # a resample holds more rounds of the one kind or of the other in two of three draws.
    assert "(95% interval 0.500 to 2.000, which includes 1)" in statement


def test_a_level_says_how_many_rounds_warmed_it_up_and_how_many_were_kept() -> None:
    level = a_level("network", {"mlx": SPREAD}, limits={"warm_up": 2, "rounds": 3})

    text = section(summary(a_document({"network": level})), "Network alone")

    assert "\n- Rounds: 2 to warm up, then 3 kept. The precision of a median" in text


def test_the_bulk_level_gives_the_medians_of_its_tuning_and_what_was_chosen() -> None:
    text = section(summary(a_document({"bulk": a_level("bulk", {"mlx": SPREAD})})), "Bulk")

    # Four files in 4 s with one worker and in 2 s with two, and in 8 s with four processes
    # of three threads.
    assert "- mlx, workers: 1 gave 1.000, 2 gave 2.000; chosen: 2" in text
    assert "- essentia, processes and threads: 4 and 3 gave 0.500; chosen: 4 and 3" in text


def test_the_network_level_holds_the_samples_of_its_tuning_and_what_was_chosen(
    tmp_path: Path,
) -> None:
    sweep = built_document(tmp_path)["levels"]["network"]["sweep"]

    assert sweep["tried"] == {
        "essentia": [
            {"settings": {"threads": 2}, "samples": "essentia-2"},
            {"settings": {"threads": 8}, "samples": "essentia-8"},
        ]
    }
    assert sweep["samples"]["essentia-8"][0]["wall_seconds"] == pytest.approx(0.2, abs=TOLERANCE)
    assert sweep["chosen"] == {"essentia": {"threads": 8}}


def test_the_network_level_gives_the_medians_of_its_tuning_and_what_was_chosen() -> None:
    text = section(summary(network_of({"mlx": SPREAD})), "Network alone")

    # 640 patches in 0.1 s with four threads and in 0.2 s with eight.
    assert "kept. The medians, in patches per second:\n" in text
    assert "  - essentia, threads: 4 gave 6,400, 8 gave 3,200; chosen: 4\n" in text


def test_the_level_of_one_track_at_a_time_says_how_many_threads_essentia_worked_with() -> None:
    levels = {"track": a_level("track", {"mlx": SPREAD, "essentia": SPREAD})}

    text = section(summary(a_document(levels)), "One track at a time")

    assert (
        "- Essentia's TensorFlow worked on an operation with 8 threads: set by "
        "TF_NUM_INTRAOP_THREADS." in text
    )


def tuning_line(text: str, system: str) -> str:
    """Give the line a summary has for the tuning of a system at the bulk level."""
    (line,) = [line for line in text.splitlines() if line.startswith(f"  - {system}, ")]
    return line


def test_a_system_whose_best_value_was_the_largest_tried_is_said_to_be_maybe_understated() -> None:
    # Two workers were the best for mlx, and no more than two were tried.
    text = summary(a_document({"bulk": a_level("bulk", {"mlx": SPREAD})}))

    assert tuning_line(text, "mlx") == (
        "  - mlx, workers: 1 gave 1.000, 2 gave 2.000; chosen: 2. Of workers, 2 is the largest "
        "value that was tried, so the best may lie beyond it and the figure of mlx may be "
        "understated."
    )


def test_of_several_settings_only_those_chosen_at_their_largest_are_said_to_be_so() -> None:
    level = a_level("bulk", {"mlx": SPREAD})
    level["sweep"]["tried"]["essentia"] = [
        {"settings": {"processes": 2, "threads": 6}, "samples": "essentia-2-6"},
        {"settings": {"processes": 12, "threads": 1}, "samples": "essentia-12-1"},
    ]
    level["sweep"]["samples"] |= {
        "essentia-2-6": passes([8.0, 8.0, 8.0]),
        "essentia-12-1": passes([4.0, 4.0, 4.0]),
    }
    level["sweep"]["chosen"]["essentia"] = {"processes": 12, "threads": 1}

    text = summary(a_document({"bulk": level}))

    # Twelve processes are the most that were tried, and one thread is not.
    assert tuning_line(text, "essentia") == (
        "  - essentia, processes and threads: 2 and 6 gave 0.500, 12 and 1 gave 1.000; chosen: "
        "12 and 1. Of processes, 12 is the largest value that was tried, so the best may lie "
        "beyond it and the figure of essentia may be understated."
    )


def test_a_system_whose_best_value_was_not_the_largest_tried_has_no_such_sentence() -> None:
    level = a_level("bulk", {"mlx": SPREAD})
    level["sweep"]["tried"]["mlx"].append({"settings": {"workers": 4}, "samples": "mlx-4"})
    level["sweep"]["samples"]["mlx-4"] = passes([3.2, 3.2, 3.2])

    text = summary(a_document({"bulk": level}))

    assert tuning_line(text, "mlx") == (
        "  - mlx, workers: 1 gave 1.000, 2 gave 2.000, 4 gave 1.250; chosen: 2"
    )


# The checks of a level.


def test_the_largest_difference_of_the_network_level_is_never_rounded_down() -> None:
    level = a_level("network", {"mlx": SPREAD, "essentia": SPREAD, "onnx": SPREAD})
    level["agreement"]["largest_difference"] = {"essentia": 2.31e-6, "onnx": 1e-6}

    text = section(summary(a_document({"network": level})), "Network alone")

    assert "differed from those of mlx by more than 2.4e-06 (the limit is 0.001)" in text


def test_a_largest_difference_that_needs_no_rounding_is_given_as_it_is() -> None:
    text = section(summary(network_of({"mlx": SPREAD, "essentia": SPREAD})), "Network alone")

    assert "by more than 2.0e-06 " in text


def test_the_track_level_gives_the_lowest_cosine_at_both_settings_of_essentias_loader() -> None:
    level = a_level("track", {"mlx": SPREAD, "essentia": SPREAD})

    text = section(summary(a_document({"track": level})), "One track at a time")

    assert (
        "- Checked before timing: with Essentia's loader at its default quality "
        "(resampleQuality=1) the cosine between the two systems' vectors of a file was at "
        "least 0.9900 (the limit is 0.95); at the faster setting that is timed here "
        "(resampleQuality=4), at least 0.9500 (the limit is 0.9)." in text
    )


def test_the_lowest_cosine_at_either_setting_is_never_rounded_up() -> None:
    level = a_level("track", {"mlx": SPREAD, "essentia": SPREAD})
    cosine = level["agreement"]["cosine"]
    cosine["default_quality"]["files"] = {"file-0.mp3": 0.99439, "file-1.mp3": 0.9961}
    cosine["timed_quality"]["files"] = {"file-0.mp3": 0.98, "file-1.mp3": 0.94528}

    text = section(summary(a_document({"track": level})), "One track at a time")

    assert "was at least 0.9943 (the limit is 0.95)" in text
    assert "at least 0.9452 (the limit is 0.9)" in text


def test_a_lowest_cosine_that_needs_no_rounding_is_given_as_it_is() -> None:
    level = a_level("track", {"mlx": SPREAD, "essentia": SPREAD})
    level["agreement"]["cosine"]["default_quality"]["files"] = {"a.mp3": 0.9943, "b.mp3": 1.0}

    text = section(summary(a_document({"track": level})), "One track at a time")

    assert "was at least 0.9943 " in text


# The statements that compare two systems.


def test_a_system_is_called_faster_when_the_interval_of_the_ratio_leaves_out_one() -> None:
    walls = [1.0, 1.1, 0.9, 1.0, 1.05]

    text = summary(network_of({"mlx": walls, "essentia": [2 * wall for wall in walls]}))

    assert statements(text) == [
        ON_THE_MACHINE + "for the network alone, mlx was faster than essentia: 2.000 times "
        "as fast by the medians (95% interval 2.000 to 2.000)."
    ]


def test_the_system_that_was_ahead_is_named_first_whatever_the_order_of_the_systems() -> None:
    walls = [1.0, 1.1, 0.9, 1.0, 1.05]

    text = summary(network_of({"mlx": [4 * wall for wall in walls], "essentia": walls}))

    (statement,) = statements(text)
    assert "essentia was faster than mlx: 4.000 times as fast" in statement


def test_systems_with_the_same_times_are_said_not_to_be_resolved() -> None:
    text = summary(network_of({"mlx": SPREAD, "essentia": SPREAD}))

    assert statements(text) == [
        ON_THE_MACHINE + "for the network alone, the difference between mlx and essentia was "
        "not resolved: by the medians mlx was 1.000 times as fast as essentia (95% interval "
        "1.000 to 1.000, which includes 1)."
    ]


def test_a_system_is_not_called_faster_when_the_printed_interval_starts_at_one() -> None:
    # The interval of the ratio runs from 1.0004 to 1.0004, which is printed as 1.000.
    text = summary(network_of({"mlx": [1.0] * 5, "essentia": [1.0004] * 5}))

    assert statements(text) == [
        ON_THE_MACHINE + "for the network alone, the difference between mlx and essentia was "
        "not resolved: by the medians mlx was 1.000 times as fast as essentia (95% interval "
        "1.000 to 1.000, which includes 1)."
    ]


def test_the_second_system_is_not_called_faster_when_the_printed_interval_ends_at_one() -> None:
    # The interval of the ratio runs from 0.9996 to 0.9996, which is printed as 1.000.
    text = summary(network_of({"mlx": [1.0004] * 5, "essentia": [1.0] * 5}))

    assert statements(text) == [
        ON_THE_MACHINE + "for the network alone, the difference between mlx and essentia was "
        "not resolved: by the medians mlx was 1.000 times as fast as essentia (95% interval "
        "1.000 to 1.000, which includes 1)."
    ]


def test_a_system_is_called_faster_when_the_printed_interval_starts_just_above_one() -> None:
    # The interval of the ratio runs from 1.0006 to 1.0006, which is printed as 1.001.
    (statement,) = statements(summary(network_of({"mlx": [1.0] * 5, "essentia": [1.0006] * 5})))

    assert "mlx was faster than essentia" in statement
    assert "(95% interval 1.001 to 1.001)" in statement


def test_the_second_system_is_called_faster_when_the_printed_interval_ends_just_under_one() -> None:
    # The interval of the ratio runs from 0.9994 to 0.9994, which is printed as 0.999.
    (statement,) = statements(summary(network_of({"mlx": [1.0006] * 5, "essentia": [1.0] * 5})))

    assert "essentia was faster than mlx" in statement
    assert "(95% interval 1.001 to 1.001)" in statement


def test_a_difference_that_is_not_resolved_is_not_called_faster_or_slower() -> None:
    mlx, essentia = IN_TURN

    (statement,) = statements(summary(network_of({"mlx": mlx, "essentia": essentia})))

    assert "was not resolved" in statement
    assert "faster" not in statement
    assert "slower" not in statement


def test_every_pair_of_systems_of_a_level_has_a_statement() -> None:
    walls = {"a": [1.0, 1.0, 1.0], "b": [2.0, 2.0, 2.0], "c": [4.0, 4.0, 4.0], "d": [8.0] * 3}

    found = statements(summary(network_of(walls)))

    pairs = ["a was faster than b", "a was faster than c", "a was faster than d"]
    pairs += ["b was faster than c", "b was faster than d", "c was faster than d"]
    assert len(found) == len(pairs)
    for pair, statement in zip(pairs, found, strict=True):
        assert pair in statement


def test_every_statement_names_the_machine_and_the_level() -> None:
    mlx, essentia = IN_TURN
    levels = {
        "network": a_level("network", {"mlx": SPREAD, "essentia": [1.0, 1.1, 1.2]}),
        "track": a_level("track", {"mlx": mlx, "essentia": essentia}),
        "bulk": a_level("bulk", {"mlx": [1.0, 1.1, 1.2], "essentia": SPREAD}),
    }

    found = statements(summary(a_document(levels)))

    assert [statement.split(", ")[:2] for statement in found] == [
        ["- On an Apple M4 Pro (Mac16,8)", "for the network alone"],
        ["- On an Apple M4 Pro (Mac16,8)", "for one track at a time"],
        ["- On an Apple M4 Pro (Mac16,8)", "for tracks in bulk"],
    ]


def test_a_statement_names_a_machine_whose_chip_is_not_known_as_that() -> None:
    record = a_document(
        {"network": a_level("network", {"mlx": SPREAD, "essentia": SPREAD})},
        changed={"chip": None, "machine_model": None},
    )

    (statement,) = statements(summary(record))

    assert statement.startswith("- On a machine whose chip is not known (model not known), ")


# The load of the rest of the machine.


def test_the_load_of_a_level_is_its_median_in_cores_and_the_share_above_one_core() -> None:
    samples = {
        # The rest of the machine used 0.2 and 0.4 cores, and then 0.6 and 3.
        "mlx": passes([1.0, 1.0], rests=[0.2, 0.4]),
        "essentia": passes([2.0, 2.0], rests=[1.2, 6.0]),
    }
    record = a_document({"network": a_level("network", {}, samples=samples)})

    text = section(summary(record), "Load from the rest of the machine")

    assert (
        "- Network alone: the rest of the machine used 0.50 cores in the median sample, and "
        "more than one core in 25% of the samples." in text
    )


def test_a_sample_is_above_one_core_when_the_rest_of_the_machine_used_more_than_one() -> None:
    # The rest of the machine used 0.5 and 1 core, and then 1.2 and 2: two of the four are
    # above one core, one of them by less than half a core.
    samples = {
        "mlx": passes([1.0, 1.0], rests=[0.5, 1.0]),
        "essentia": passes([1.0, 1.0], rests=[1.2, 2.0]),
    }
    record = a_document({"network": a_level("network", {}, samples=samples)})

    text = section(summary(record), "Load from the rest of the machine")

    assert "more than one core in 50% of the samples." in text


def split_lines(text: str) -> list[str]:
    """Give the lines of a summary that are set under the load of a level."""
    load = section(text, "Load from the rest of the machine")
    return [line for line in load.splitlines() if line.startswith("  - ")]


def test_every_pair_has_its_ratio_over_all_the_rounds_and_over_the_quieter_half() -> None:
    samples = {
        # The rest of the machine was busy in the first two rounds and idle in the last two.
        "mlx": passes([1.0, 1.0, 1.0, 1.0], rests=[3.0, 3.0, 0.0, 0.0]),
        "essentia": passes([4.0, 4.0, 2.0, 2.0], rests=[12.0, 12.0, 0.0, 0.0]),
    }
    record = a_document({"network": a_level("network", {}, samples=samples)})

    assert split_lines(summary(record)) == [
        "  - mlx against essentia: the ratio of the medians was 3.000 over all 4 kept rounds, "
        "and 2.000 over the quieter 2."
    ]


def test_the_load_of_a_round_is_the_mean_of_the_cores_of_its_samples() -> None:
    samples = {
        # The rest of the machine used 0, 0.2, 0.5 and 3 cores, and then 1, 2, 0 and 0.1. So
        # the rounds had loads of 0.5, 1.1, 0.25 and 1.55, and the first and the third were
        # the quieter half. By the samples of mlx alone it would be the first two, by those of
        # essentia alone the last two.
        "mlx": passes([1.0, 1.0, 1.0, 1.0], rests=[0.0, 0.2, 0.5, 3.0]),
        "essentia": passes([2.0, 3.0, 6.0, 9.0], rests=[2.0, 6.0, 0.0, 0.9]),
    }
    record = a_document({"network": a_level("network", {}, samples=samples)})

    (line,) = split_lines(summary(record))

    assert line.endswith("was 4.500 over all 4 kept rounds, and 4.000 over the quieter 2.")


def test_the_quieter_half_of_an_odd_number_of_rounds_is_rounded_up() -> None:
    samples = {
        "mlx": passes([1.0] * 5, rests=[0.0, 0.1, 0.2, 0.3, 0.4]),
        "essentia": passes([2.0, 3.0, 4.0, 5.0, 6.0], rests=[0.0, 0.3, 0.8, 1.5, 2.4]),
    }
    record = a_document({"network": a_level("network", {}, samples=samples)})

    (line,) = split_lines(summary(record))

    # The three quietest rounds took essentia 2 s, 3 s and 4 s.
    assert line.endswith("was 4.000 over all 5 kept rounds, and 3.000 over the quieter 3.")


def test_of_rounds_with_the_same_load_the_earlier_is_the_quieter() -> None:
    walls = {"mlx": [1.0, 1.0, 1.0, 1.0], "essentia": [4.0, 4.0, 2.0, 2.0]}

    (line,) = split_lines(summary(network_of(walls)))

    assert line.endswith("was 3.000 over all 4 kept rounds, and 4.000 over the quieter 2.")


def test_a_ratio_of_the_load_section_names_first_the_system_its_statement_names_first() -> None:
    walls = {"mlx": [8.0, 8.0, 4.0, 4.0], "essentia": [1.0, 1.0, 1.0, 1.0]}

    text = summary(network_of(walls))

    (statement,) = statements(text)
    assert "essentia was faster than mlx: 6.000 times" in statement
    assert split_lines(text) == [
        "  - essentia against mlx: the ratio of the medians was 6.000 over all 4 kept rounds, "
        "and 8.000 over the quieter 2."
    ]


def test_every_pair_of_systems_of_a_level_has_its_ratios_under_the_load_of_the_level() -> None:
    walls = {"a": [1.0] * 4, "b": [2.0] * 4, "c": [4.0] * 4}
    levels = {
        "network": a_level("network", walls),
        "track": a_level("track", {"mlx": [1.0] * 4, "essentia": [3.0] * 4}),
    }

    load = section(summary(a_document(levels)), "Load from the rest of the machine")

    lines = [
        line.partition(":")[0] for line in load.splitlines() if line.startswith(("- ", "  - "))
    ]
    assert lines == [
        "- Network alone",
        "  - a against b",
        "  - a against c",
        "  - b against c",
        "- Network alone, the rounds of its tuning",
        "- One track at a time",
        "  - mlx against essentia",
    ]


def test_a_level_with_fewer_than_four_rounds_is_said_to_have_too_few_to_split() -> None:
    walls = {"mlx": [1.0, 1.0, 1.0], "essentia": [2.0, 2.0, 2.0], "onnx": [3.0, 3.0, 3.0]}

    assert split_lines(summary(network_of(walls))) == [
        "  - Too few rounds were kept to split them: 3."
    ]


def test_a_level_of_one_system_has_nothing_under_its_load() -> None:
    assert split_lines(summary(network_of({"mlx": [1.0] * 4}))) == []


def test_the_load_section_says_how_the_quieter_half_of_the_rounds_is_chosen() -> None:
    text = section(summary(network_of({"mlx": SPREAD})), "Load from the rest of the machine")

    assert (
        "The load of a round is the mean of that figure over its samples, one of each system. "
        "The quieter half of a level's rounds is the first half, rounded up, of its kept "
        "rounds in the order of their load, the least first and the earlier first of two "
        "that are equal." in text
    )


def test_the_load_section_says_the_quieter_half_is_not_a_corrected_result() -> None:
    text = section(summary(network_of({"mlx": SPREAD})), "Load from the rest of the machine")

    assert "half the data, chosen after the run" in text
    assert "an indication of how much the load mattered and not a corrected result" in text


def test_the_tuning_of_the_bulk_level_has_a_line_of_load_of_its_own() -> None:
    level = a_level("bulk", {"mlx": SPREAD})
    # The rest of the machine used 0.5, 1 and 1.5 cores, then 2, 2 and 2, then 0.25 each time.
    level["sweep"]["samples"] = {
        "mlx-1": passes([4.0, 4.0, 4.0], rests=[2.0, 4.0, 6.0]),
        "mlx-2": passes([2.0, 2.0, 2.0], rests=[4.0, 4.0, 4.0]),
        "essentia-4-3": passes([8.0, 8.0, 8.0], rests=[2.0, 2.0, 2.0]),
    }

    text = section(summary(a_document({"bulk": level})), "Load from the rest of the machine")

    assert (
        "- Bulk, the rounds of its tuning: the rest of the machine used 1.00 cores in the "
        "median sample, and more than one core in 44% of the samples. The values the level "
        "was measured with were chosen under that load." in text.splitlines()
    )


def test_a_level_that_was_not_tuned_has_no_line_of_load_for_tuning() -> None:
    levels = {"track": a_level("track", {"mlx": SPREAD})}

    assert "tuning" not in section(summary(a_document(levels)), "Load from the rest of the machine")


def closing_of_the_load(text: str) -> str:
    """Give the paragraph a summary ends its section on load with."""
    return section(text, "Load from the rest of the machine").rstrip().splitlines()[-1]


def test_the_load_section_says_which_systems_load_slows_for_the_network_alone() -> None:
    text = closing_of_the_load(summary(network_of({"mlx": SPREAD})))

    assert text.startswith(
        "Other work on the CPU slows whatever runs on the CPU. For the network alone that is "
        "Essentia and ONNX Runtime on the CPU, and hardly the two systems that compute on "
        "the GPU, so load there favours the two on the GPU."
    )


def test_the_load_section_says_load_can_move_the_ratio_either_way_where_both_decode() -> None:
    text = closing_of_the_load(summary(network_of({"mlx": SPREAD})))

    assert (
        "For one track at a time and for tracks in bulk, both systems decode on the CPU and "
        "Essentia also computes there, so load can move their ratio either way." in text
    )


def test_the_load_section_does_not_say_that_load_flatters_one_side_at_every_level() -> None:
    text = section(summary(network_of({"mlx": SPREAD})), "Load from the rest of the machine")

    assert "flatters" not in text
    assert "much more than" not in text


def test_the_load_section_ends_by_pointing_to_what_the_load_did_in_this_run() -> None:
    text = closing_of_the_load(summary(network_of({"mlx": SPREAD})))

    assert text.endswith(" The lines above show what it did in this run.")


# How to read the numbers.


def test_the_notes_say_the_figures_are_for_this_machine_only() -> None:
    text = section(summary(network_of({"mlx": SPREAD})), "How to read these numbers")

    assert "say nothing about another" in text


def test_the_note_on_intervals_says_the_blocks_allow_for_only_part_of_the_load() -> None:
    text = section(summary(network_of({"mlx": SPREAD})), "How to read these numbers")

    assert (
        "- An interval describes this run. Rounds close in time are alike when other work on "
        "the machine comes and goes, and the intervals allow for that by drawing the rounds "
        "in blocks of rounds in a row. They allow for only part of it: where rounds were much "
        "alike, the intervals, those of the ratios too, are still narrower than the truth.\n"
        in text
    )


def test_the_note_on_generated_audio_says_the_cosines_do_not_carry_over_to_music() -> None:
    levels = {"track": a_level("track", {"mlx": SPREAD, "essentia": SPREAD})}

    text = section(summary(a_document(levels)), "How to read these numbers")

    assert (
        "suits Essentia's fixed batches of 64 slightly. The cosines of the check for one "
        "track at a time are for noise as well, and do not carry over to music.\n" in text
    )


def test_the_note_on_generated_audio_is_silent_on_cosines_where_none_were_checked() -> None:
    levels = {name: a_level(name, {"mlx": SPREAD}) for name in ("network", "bulk")}

    text = section(summary(a_document(levels)), "How to read these numbers")

    assert "suits Essentia's fixed batches of 64 slightly.\n" in text
    assert "carry over" not in text


def test_the_note_on_generated_audio_is_given_for_generated_audio_only() -> None:
    levels = {"network": a_level("network", {"mlx": SPREAD})}

    generated = summary(a_document(levels))
    real = summary(a_document(levels, real_tracks=True))

    assert "generated noise" in section(generated, "How to read these numbers")
    assert "119, 240 and 361 patches" in generated
    assert "noise" not in section(real, "How to read these numbers")
    assert "2 real tracks" in real


def test_the_notes_on_loading_and_on_bulk_are_given_for_the_levels_they_are_about() -> None:
    network = summary(network_of({"mlx": SPREAD}))
    bulk = summary(a_document({"bulk": a_level("bulk", {"mlx": SPREAD})}))

    assert "resampling" not in network
    assert "from its start to its end" not in network
    assert "resampling" in section(bulk, "How to read these numbers")
    assert "from its start to its end" in section(bulk, "How to read these numbers")


def test_the_note_on_loading_says_the_setting_makes_essentia_faster_and_moves_its_vectors() -> None:
    text = summary(a_document({"track": a_level("track", {"mlx": SPREAD, "essentia": SPREAD})}))

    assert (
        "- Essentia's loader ran at its fastest resampling setting, which was chosen in its "
        "favour: it makes Essentia faster. It also changes Essentia's vectors, by an amount "
        "that depends on the audio: the check of the level gives the cosines at both settings."
        in section(text, "How to read these numbers")
    )
