"""The results file of a run of the benchmark, and the summary that is made from it.

A run ends in one document of plain data: dictionaries, lists, text, numbers, true, false
and null, which is what a JSON file holds. It says when the run was made and with what, what
machine and which versions it was made on, which audio it measured, and for every level it
has every sample of every kept round as it was taken. Nothing that is worked out from the
samples is in it: no median, no interval, no ratio. A level does hold how many rounds in a
row a block of its bootstrap took, which follows from its number of rounds alone, so that
the summary takes its intervals as the rule that ended the level took them.

The summary is made from that document and from nothing else. So it can be printed again
from a results file at any time, and every figure in it can be traced to the samples it was
worked out from. It is plain text that is also Markdown.

A results file is meant to be published, so nothing in it says whose machine it was made on.
A file is recorded by its name and never by its folder, a real track by the label it was
given in place of its name, and neither the name of the machine nor that of its user is
asked for.

Nothing here starts a program, reads a clock or looks for an installed package. What runs a
system program and what gives the version of a package are passed in, and so are the times.
The only files that are read are the two model files, for their hashes. Only the standard
library is used, so a summary can be printed where none of the systems that were measured
is installed.
"""

import re
import statistics
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from functools import partial
from importlib.metadata import PackageNotFoundError
from itertools import combinations
from pathlib import Path
from typing import Any

from benchmarks._audio import AudioFile, Runner, sha256_of
from benchmarks._rounds import Rounds
from benchmarks._stats import (
    block_length,
    median,
    median_interval,
    median_ratio,
    median_ratio_interval,
    precision,
)
from benchmarks._timing import Sample

# The version of the layout of a document. It goes up when a document is laid out in another
# way, and a summary is made only of a document of this version. Since version 2 the level
# of one track at a time holds its cosines at two settings of Essentia's loader, and since
# version 3 the environment holds the commit that was measured, since version 4 a level
# holds the length of the blocks its intervals are taken in, since version 5 a tuning tries
# a system at points of one or more settings, since version 6 the network level is tuned, and
# since version 7 a level keeps a fixed number of rounds.
FORMAT = 7

# The packages whose versions are recorded, by the names they are installed under, each with
# the name a summary has for it.
_PACKAGES = {
    "mlx-music-similarity": "mlx-music-similarity",
    "mlx": "MLX",
    "essentia-tensorflow": "Essentia",
    "onnxruntime": "ONNX Runtime",
    "numpy": "NumPy",
}

# What `pmset` calls the two sources of power that are told apart.
_MAINS = "AC Power"
_BATTERY = "Battery Power"

# What a summary has in place of a field that is null.
_NOT_KNOWN = "not known"

# How many names of files a summary spells out. Of more files it gives only the number.
_SPELLED_OUT = 6

# How many digits of the hash of a commit a summary gives.
_SHORT_HASH = 7

# What ONNX Runtime calls the provider that runs a network through Core ML, and the option
# of it that says which units Core ML may compute on.
_COREML_PROVIDER = "CoreMLExecutionProvider"
_COMPUTE_UNITS = "MLComputeUnits"

# What a summary says Core ML was held to, by the value of that option. Of a value that is
# not here it says nothing.
_HELD_TO = {"CPUAndGPU": "the CPU and the GPU"}

# The fewest kept rounds of a level that are split by their load. With fewer, a half holds
# too little to be set beside the whole.
_FEWEST_TO_SPLIT = 4


def environment(
    run: Runner,
    version: Callable[[str], str],
    *,
    python: str,
    weights: tuple[str, str],
    onnx: Path,
    essentia_graph: Path,
    repository: Path,
) -> dict[str, Any]:
    """Give the part of a document that says what machine and which versions a run was made on.

    The machine is asked of `sysctl`, one value at a time, the source of power of `pmset`,
    ffmpeg of itself, and git of the commit that is checked out and of whether anything in
    the working tree differs from it, a file git does not know of included. A field whose
    program is not there or fails, or writes something that cannot be read, is null. So is
    the version of a package that is not installed.

    Args:
        run: Runs a program, and gives what it wrote to its standard output.
        version: Gives the version of an installed package, by the name it is installed
            under, and raises `PackageNotFoundError` for one that is not installed.
        python: The version of the Python that runs the benchmark.
        weights: The name of the file of the weights of this package, and the SHA-256 the
            package pins for it.
        onnx: The ONNX file of the model. Its name and its hash are recorded.
        essentia_graph: The graph Essentia loads. Its name and its hash are recorded.
        repository: The folder of the repository the benchmark is run from. Git is sent
            there, and nothing of the folder is recorded.
    """
    ask = partial(_ask, run)
    git = ("git", "-C", str(repository))
    changes = _written(run, [*git, "status", "--porcelain"])
    ffmpeg = ask(["ffmpeg", "-version"])
    power = ask(["pmset", "-g", "batt"])
    weights_name, weights_hash = weights
    return {
        "machine_model": ask(["sysctl", "-n", "hw.model"]),
        "chip": ask(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "performance_cores": _whole(ask(["sysctl", "-n", "hw.perflevel0.physicalcpu"])),
        "efficiency_cores": _whole(ask(["sysctl", "-n", "hw.perflevel1.physicalcpu"])),
        "memory_bytes": _whole(ask(["sysctl", "-n", "hw.memsize"])),
        "os_version": ask(["sysctl", "-n", "kern.osproductversion"]),
        "python_version": python,
        "packages": {name: _version_of(version, name) for name in _PACKAGES},
        "ffmpeg": None if ffmpeg is None else ffmpeg.splitlines()[0],
        "weights": {"name": weights_name, "sha256": weights_hash},
        "onnx": _hashed(onnx),
        "essentia_graph": _hashed(essentia_graph),
        "on_mains_power": None if power is None else on_mains_power(power),
        "commit": ask([*git, "rev-parse", "HEAD"]),
        "uncommitted_changes": None if changes is None else bool(changes),
    }


@dataclass(frozen=True)
class CosineCheck:
    """How close the two systems' vectors of every file were, at one setting of Essentia's loader.

    Attributes:
        resample_quality: The setting of the loader: which of its ways of resampling it used.
        limit: The least a cosine was allowed to be.
        cosines: For every file, by its name, the cosine between the two systems' vectors.
    """

    resample_quality: int
    limit: float
    cosines: Mapping[str, float]


@dataclass(frozen=True)
class Tuning:
    """What the tuning of a level tried, what it measured, and what it chose.

    Attributes:
        tried: For each system, by its name, every point that was tried: the settings of
            the point by their names, by the name its samples go by in `rounds`.
        limits: The numbers that decided the rounds of the tuning.
        rounds: The samples of the kept rounds of the tuning, and the order of each round.
        chosen: For each system, by its name, the settings it was measured with after.
    """

    tried: Mapping[str, Mapping[str, Mapping[str, int]]]
    limits: Mapping[str, float]
    rounds: Rounds[Sample]
    chosen: Mapping[str, Mapping[str, int]]


def on_mains_power(text: str) -> bool | None:
    """Read from what `pmset -g batt` wrote whether the machine was on mains power.

    It is true when the source of power that is named is the mains, false when it is the
    battery, and null when it is another one or none is named.
    """
    named = re.search(r"drawing from '([^']*)'", text)
    if named is None or named[1] not in (_MAINS, _BATTERY):
        return None
    return named[1] == _MAINS


def network_record(
    *,
    files: Sequence[AudioFile],
    patches: int,
    batch_size: int,
    settings: Mapping[str, Mapping[str, object]],
    differences: Mapping[str, float],
    difference_limit: float,
    limits: Mapping[str, float],
    rounds: Rounds[Sample],
    tuning: Tuning,
) -> dict[str, Any]:
    """Give the part of a document that holds the level of the network alone, its tuning too.

    Args:
        files: The audio files the patches were made from.
        patches: How many patches a system gets through in one sample.
        batch_size: How many of them it is given in one call.
        settings: What each system was run with, by its name.
        differences: For every system but the first, by its name, the largest difference
            between its embeddings of the first batch and the first system's.
        difference_limit: The most such a difference was allowed to be.
        limits: The numbers that decided how many rounds were measured.
        rounds: The samples of the kept rounds, and the order of each round.
        tuning: What the tuning of the threads tried, measured and chose.
    """
    return {
        "files": _names(files),
        "patches": patches,
        "batch_size": batch_size,
        "settings": _plain(settings),
        "agreement": {"largest_difference": _plain(differences), "limit": difference_limit},
        "limits": _plain(limits),
        **_measured(rounds),
        "bootstrap_block": _block(rounds),
        "sweep": _sweep(tuning),
    }


def track_record(
    *,
    files: Sequence[AudioFile],
    settings: Mapping[str, Mapping[str, object]],
    checked: CosineCheck,
    timed: CosineCheck,
    limits: Mapping[str, float],
    rounds: Rounds[Sample],
) -> dict[str, Any]:
    """Give the part of a document that holds the level of one track at a time.

    Args:
        files: The audio files of a sample, in the order a system is given them.
        settings: What each system was run with, by its name.
        checked: The cosines with Essentia's loader as it is by default, which is what
            says whether the two systems compute the same thing.
        timed: The cosines with the setting of Essentia's loader that is timed.
        limits: The numbers that decided how many rounds were measured.
        rounds: The samples of the kept rounds, and the order of each round.
    """
    return {
        "files": _names(files),
        "settings": _plain(settings),
        "agreement": {
            "cosine": {
                name: {
                    "resample_quality": check.resample_quality,
                    "limit": check.limit,
                    "files": _plain(check.cosines),
                }
                for name, check in (("default_quality", checked), ("timed_quality", timed))
            }
        },
        "limits": _plain(limits),
        **_measured(rounds),
        "bootstrap_block": _block(rounds),
    }


def bulk_record(
    *,
    files: Sequence[AudioFile],
    settings: Mapping[str, Mapping[str, object]],
    limits: Mapping[str, float],
    rounds: Rounds[Sample],
    tuning: Tuning,
) -> dict[str, Any]:
    """Give the part of a document that holds the bulk level, its tuning too.

    Args:
        files: The audio files, all of which a system analyses in one sample.
        settings: What each system was measured with, by its name.
        limits: The numbers that decided how many rounds were measured.
        rounds: The samples of the kept rounds, and the order of each round.
        tuning: What the tuning tried, measured and chose.
    """
    return {
        "files": _names(files),
        "settings": _plain(settings),
        "limits": _plain(limits),
        **_measured(rounds),
        "bootstrap_block": _block(rounds),
        "sweep": _sweep(tuning),
    }


def document(
    *,
    started: datetime,
    ended: datetime,
    seed: int,
    limits: Mapping[str, float],
    trial: bool,
    environment: Mapping[str, object],
    real_tracks: bool,
    audio: Sequence[AudioFile],
    levels: Mapping[str, Mapping[str, object]],
) -> dict[str, Any]:
    """Put everything a run measured and was made with into one document of plain data.

    Args:
        started: When the run started, with its offset from UTC.
        ended: When it ended, with its offset from UTC.
        seed: What decided the order of every round.
        limits: The numbers that decided how many rounds a level was measured for.
        trial: Whether those numbers were lowered, so that the run is not one to publish.
        environment: What `environment` gave.
        real_tracks: Whether the audio is a folder of real tracks and not the generated set.
        audio: The audio files of the run. Each is recorded by the name its record has for
            a report, with its hash, its format and its duration.
        levels: The levels that were measured, by their names and in the order they were
            measured in, each as its builder gave it.

    Raises:
        ValueError: If one of the two times does not have its offset from UTC.
    """
    return {
        "format": FORMAT,
        "started": _moment(started),
        "ended": _moment(ended),
        "run": {"seed": seed, "limits": _plain(limits), "levels": list(levels), "trial": trial},
        "environment": _plain(environment),
        "audio": {
            "real_tracks": real_tracks,
            "files": [
                {
                    "name": file.name,
                    "sha256": file.sha256,
                    "format": file.format,
                    "seconds": file.seconds,
                }
                for file in audio
            ],
        },
        "levels": _plain(levels),
    }


def results_name(started: datetime, model: str | None) -> str:
    """Give the name a results file has when none is asked for: the day, then the machine.

    The machine is the identifier of its model in lower case, with whatever is neither a
    letter nor a digit turned into a hyphen, or "unknown" when there is no identifier.
    """
    safe = re.sub(r"[^a-z0-9]+", "-", (model or "").lower()).strip("-")
    return f"{started.date().isoformat()}-{safe or 'unknown'}.json"


def patches_per_second(patches: int, wall_seconds: float) -> float:
    """Give the rate of a pass that took so many wall seconds for so many patches."""
    return patches / wall_seconds


def seconds_per_track(tracks: int, wall_seconds: float) -> float:
    """Give the time a track took in a pass that took so many wall seconds for so many tracks."""
    return wall_seconds / tracks


def tracks_per_second(tracks: int, wall_seconds: float) -> float:
    """Give the rate of a pass that took so many wall seconds for so many tracks."""
    return tracks / wall_seconds


def summary(document: Mapping[str, Any]) -> str:
    """Give the summary of a run, worked out from its document and from nothing else.

    Raises:
        ValueError: If the document is not laid out in the version this code reads.
    """
    if document.get("format") != FORMAT:
        raise ValueError(
            f"the results are in format {document.get('format')!r}, and only format {FORMAT} "
            "can be read here"
        )
    machine = _machine(document["environment"])
    levels = document["levels"]
    lines = _heading(document, machine)
    for name, level in levels.items():
        lines += ["", *_level(_KINDS[name], level, machine)]
    lines += ["", *_load(levels), "", *_notes(document)]
    return "\n".join(lines)


@dataclass(frozen=True)
class _Kind:
    """What a summary knows of one of the three levels.

    Attributes:
        title: The heading of the level.
        phrase: How a statement that compares two systems names the level.
        unit: The unit the level is compared in.
        in_unit: Gives, for a level of a document, what turns the wall seconds of a sample
            into that unit.
        describe: Gives the lines that say what a pass of the level is and how the systems
            were checked.
    """

    title: str
    phrase: str
    unit: str
    in_unit: Callable[[Mapping[str, Any]], Callable[[float], float]]
    describe: Callable[[Mapping[str, Any]], list[str]]


def _describe_network(level: Mapping[str, Any]) -> list[str]:
    """Say what a pass of the network level is, how it was tuned, and how far apart it was."""
    lines = [
        f"- A pass is {level['patches']} patches in batches of {level['batch_size']}, "
        f"made from {_files(level['files'])}.",
        *_describe_tuning(
            level["sweep"], partial(patches_per_second, level["patches"]), "patches per second"
        ),
    ]
    differences = level["agreement"]["largest_difference"]
    if differences:
        reference = next(iter(level["samples"]))
        lines.append(
            f"- Checked before timing: on one batch, no system's embeddings differed from "
            f"those of {reference} by more than {_rounded_up(max(differences.values()))} "
            f"(the limit is {level['agreement']['limit']:g})."
        )
    return lines


def _describe_tracks(level: Mapping[str, Any]) -> list[str]:
    """Say what a pass of the level of one track at a time is, and how its systems were run."""
    lines = [f"- A pass is {_files(level['files'])}, each in a call of its own."]
    essentia = level["settings"].get("essentia")
    if essentia is not None:
        lines.append(
            f"- Essentia's TensorFlow worked on an operation with {essentia['threads']} "
            f"threads: {essentia['threads_note']}."
        )
    checked, timed = (
        level["agreement"]["cosine"][name] for name in ("default_quality", "timed_quality")
    )
    if checked["files"] and timed["files"]:
        lines.append(
            "- Checked before timing: with Essentia's loader at its default quality "
            f"(resampleQuality={checked['resample_quality']}) the cosine between the two "
            f"systems' vectors of a file was {_lowest(checked)}; at the faster setting that "
            f"is timed here (resampleQuality={timed['resample_quality']}), {_lowest(timed)}."
        )
    return lines


def _lowest(check: Mapping[str, Any]) -> str:
    """Say what the cosines of a check were at least, and what they had to be."""
    return (
        f"at least {_rounded_down(min(check['files'].values()))} (the limit is {check['limit']:g})"
    )


def _describe_bulk(level: Mapping[str, Any]) -> list[str]:
    """Say what a pass of the bulk level is, and what its tuning gave."""
    return [
        f"- A pass is {_files(level['files'])} in a process of its own, timed from its "
        "start to its end.",
        *_describe_tuning(
            level["sweep"], partial(tracks_per_second, len(level["files"])), "tracks per second"
        ),
    ]


def _describe_tuning(
    sweep: Mapping[str, Any], in_unit: Callable[[float], float], unit: str
) -> list[str]:
    """Say how a level was tuned: the median of every point tried, and what was chosen.

    A point is given by the values of its settings, joined by "and" when there are several.
    A setting whose chosen value is the largest that was tried gets a sentence that says the
    best may lie beyond it: past the largest value there is nothing to compare it with.
    """
    lines = [
        f"- Tuned first, with {_counted(sweep['limits']['warm_up'], 'round')} to warm up and "
        f"{sweep['limits']['rounds']} kept. The medians, in {unit}:"
    ]
    for system, points in sweep["tried"].items():
        names = " and ".join(points[0]["settings"])
        medians = ", ".join(
            f"{_values(point['settings'])} gave "
            f"{_figure(in_unit(median(_walls(sweep['samples'][point['samples']]))))}"
            for point in points
        )
        chosen = sweep["chosen"][system]
        edges = "".join(
            f". Of {name}, {value} is the largest value that was tried, so the best may lie "
            f"beyond it and the figure of {system} may be understated"
            for name, value in chosen.items()
            if value == max(point["settings"][name] for point in points)
        )
        lines.append(
            f"  - {system}, {names}: {medians}; chosen: {_values(chosen)}"
            + (f"{edges}." if edges else "")
        )
    return lines


def _values(settings: Mapping[str, int]) -> str:
    """Write the values of the settings of a point, in their order, joined by "and"."""
    return " and ".join(str(value) for value in settings.values())


# The three levels, by the names a document has for them.
_KINDS = {
    "network": _Kind(
        title="Network alone",
        phrase="for the network alone",
        unit="patches per second",
        in_unit=lambda level: partial(patches_per_second, level["patches"]),
        describe=_describe_network,
    ),
    "track": _Kind(
        title="One track at a time",
        phrase="for one track at a time",
        unit="seconds per track",
        in_unit=lambda level: partial(seconds_per_track, len(level["files"])),
        describe=_describe_tracks,
    ),
    "bulk": _Kind(
        title="Bulk",
        phrase="for tracks in bulk",
        unit="tracks per second",
        in_unit=lambda level: partial(tracks_per_second, len(level["files"])),
        describe=_describe_bulk,
    ),
}


def _heading(document: Mapping[str, Any], machine: str) -> list[str]:
    """Give the top of a summary: the machine and the day, then what the run was made with."""
    found = document["environment"]
    run = document["run"]
    audio = document["audio"]
    memory = found["memory_bytes"]
    power = {True: "on mains power", False: "on battery", None: _NOT_KNOWN}
    versions = [f"Python {_known(found['python_version'])}"] + [
        f"{shown} {_known(found['packages'][name])}" for name, shown in _PACKAGES.items()
    ]
    files = len(audio["files"])
    held_to = _held_to(document["levels"])
    return [
        *(["trial run: not for publication", ""] if run["trial"] else []),
        f"# Benchmark on {machine}, {document['started'][:10]}",
        "",
        f"- Performance cores: {_known(found['performance_cores'])}",
        f"- Efficiency cores: {_known(found['efficiency_cores'])}",
        f"- Memory: {_NOT_KNOWN if memory is None else f'{memory / 2**30:g} GB'}",
        f"- Operating system: macOS {_known(found['os_version'])}",
        f"- Power: {power[found['on_mains_power']]}",
        f"- Versions: {', '.join(versions)}",
        f"- ffmpeg: {_known(found['ffmpeg'])}",
        f"- Commit: {_commit(found)}",
        "- Audio: "
        + (
            _counted(files, "real track")
            if audio["real_tracks"]
            else f"{_counted(files, 'generated file')} of noise"
        ),
        f"- Run: started {document['started']}, ended {document['ended']}, seed {run['seed']}",
        "- Systems: mlx is this package, essentia is Essentia with TensorFlow, and "
        "onnxruntime-cpu and onnxruntime-coreml are ONNX Runtime on the CPU and through "
        "Core ML." + ("" if held_to is None else f" Core ML was held to {held_to}."),
    ]


def _held_to(levels: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Say which units Core ML was allowed to compute on for the network alone.

    That is read from the settings the level has for ONNX Runtime through Core ML. Where the
    level was not measured, or its settings do not say, there is nothing to give.
    """
    settings = levels.get("network", {}).get("settings", {}).get("onnxruntime-coreml", {})
    for provider in settings.get("providers", []):
        # A provider that was given options is its name and then the options.
        if isinstance(provider, list) and provider[0] == _COREML_PROVIDER:
            return _HELD_TO.get(provider[1].get(_COMPUTE_UNITS))
    return None


def _level(kind: _Kind, level: Mapping[str, Any], machine: str) -> list[str]:
    """Give the section of a summary for one level: its passes, its table and its statements."""
    limits = level["limits"]
    block = level["bootstrap_block"]
    walls = {name: _walls(samples) for name, samples in level["samples"].items()}
    in_unit = kind.in_unit(level)
    rows = [["system", "kept rounds", f"median, {kind.unit}", "95% interval", "precision"]]
    reached = {name: precision(of_system, block=block) for name, of_system in walls.items()}
    for name, of_system in walls.items():
        interval = median_interval(of_system, block=block)
        low, high = sorted(in_unit(end) for end in (interval.low, interval.high))
        rows.append(
            [
                name,
                str(len(of_system)),
                _figure(in_unit(median(of_system))),
                f"{_figure(low)} to {_figure(high)}",
                f"{reached[name]:.2%}",
            ]
        )
    lines = [
        f"## {kind.title}",
        "",
        *kind.describe(level),
        f"- Rounds: {limits['warm_up']} to warm up, then {limits['rounds']} kept. The "
        "precision of a median is how far its 95% interval "
        "reaches from it, on the wall seconds of a pass. The intervals are taken by a "
        f"bootstrap that draws the rounds in blocks of {_counted(block, 'round')} in a row.",
        "",
        *_table(rows),
    ]
    if len(walls) > 1:
        lines += [
            "",
            "Every pair of systems, by the ratio of their medians of wall seconds and the "
            "95% interval of that ratio:",
            "",
            *(
                f"- {_statement(machine, kind.phrase, first, second, walls, block)}"
                for first, second in combinations(walls, 2)
            ),
        ]
    return lines


def _statement(
    machine: str,
    phrase: str,
    first: str,
    second: str,
    walls: Mapping[str, Sequence[float]],
    block: int,
) -> str:
    """Give the one sentence that compares two systems of a level.

    The ratio says how many times as fast one system was as the other: the median of the
    other's wall seconds over its own. Only when the 95% interval of that ratio leaves out 1
    is a system said to have been faster, and it is then the one named first. Otherwise the
    sentence says that the difference was not resolved, and gives the ratio for the system
    that comes first in the document.

    Whether the interval leaves out 1 is decided on its ends as the sentence prints them, to
    three decimals. An end that is printed as 1.000 does not leave out 1, on whichever side
    of 1 it lies.
    """
    first, second = _named_first(first, second, walls, block)
    low, high = _printed_ends(walls[second], walls[first], block)
    ratio = median_ratio(walls[second], walls[first])
    ends = f"{low} to {high}"
    if float(low) > 1:
        return (
            f"On {machine}, {phrase}, {first} was faster than {second}: {ratio:.3f} times "
            f"as fast by the medians (95% interval {ends})."
        )
    return (
        f"On {machine}, {phrase}, the difference between {first} and {second} was not "
        f"resolved: by the medians {first} was {ratio:.3f} times as fast as {second} "
        f"(95% interval {ends}, which includes 1)."
    )


def _named_first(
    first: str, second: str, walls: Mapping[str, Sequence[float]], block: int
) -> tuple[str, str]:
    """Give two systems of a level in the order a summary names them in: whose ratio it gives.

    That is the order they have in the document, unless the second was faster: the whole
    95% interval of the ratio, as it is printed, lies on its side of 1.
    """
    _, high = _printed_ends(walls[second], walls[first], block)
    return (second, first) if float(high) < 1 else (first, second)


def _printed_ends(
    numerator: Sequence[float], denominator: Sequence[float], block: int
) -> tuple[str, str]:
    """Give the two ends of the 95% interval of a ratio of medians as a statement prints them.

    The interval is taken in blocks of `block` rounds in a row.
    """
    interval = median_ratio_interval(numerator, denominator, block=block)
    return f"{interval.low:.3f}", f"{interval.high:.3f}"


def _load(levels: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Give the section that says how busy the rest of the machine was during each level.

    Under a level, every pair of its systems has the ratio of its medians twice: over all
    the kept rounds and over the half of them in which the rest of the machine did least.
    """
    lines = [
        "## Load from the rest of the machine",
        "",
        "A sample is one pass of one system. The CPU seconds everything else on the machine "
        "used during it, divided by its wall seconds, are the cores the rest of the machine "
        "kept busy.",
        "",
        "The load of a round is the mean of that figure over its samples, one of each system. "
        "The quieter half of a level's rounds is the first half, rounded up, of its kept "
        "rounds in the order of their load, the least first and the earlier first of two "
        "that are equal. Under each level, every pair of its systems has the ratio of its "
        "medians of wall seconds, the system named second over the system named first: once "
        "over all the kept rounds, which is the figure of the level's own section, and once "
        "over the quieter half alone. The quieter half is half the data, chosen after the "
        "run, and its ratio has no interval: it is an indication of how much the load "
        "mattered and not a corrected result.",
        "",
    ]
    for name, level in levels.items():
        title = _KINDS[name].title
        lines += [
            f"- {title}: {_busy(level['samples'])}",
            *_split_by_load(level["samples"], level["bootstrap_block"]),
        ]
        if "sweep" in level:
            lines.append(
                f"- {title}, the rounds of its tuning: {_busy(level['sweep']['samples'])} The "
                "values the level was measured with were chosen under that load."
            )
    return [
        *lines,
        "",
        "Other work on the CPU slows whatever runs on the CPU. For the network alone that is "
        "Essentia and ONNX Runtime on the CPU, and hardly the two systems that compute on "
        "the GPU, so load there favours the two on the GPU. For one track at a time and for "
        "tracks in bulk, both systems decode on the CPU and Essentia also computes there, so "
        "load can move their ratio either way. The lines above show what it did in this run.",
    ]


def _busy(samples: Mapping[str, Sequence[Mapping[str, float]]]) -> str:
    """Say how many cores the rest of the machine kept busy during the samples of every system."""
    cores = [_cores(sample) for of_system in samples.values() for sample in of_system]
    above = sum(1 for busy in cores if busy > 1) / len(cores)
    return (
        f"the rest of the machine used {median(cores):.2f} cores in the median sample, and "
        f"more than one core in {above:.0%} of the samples."
    )


def _split_by_load(samples: Mapping[str, Sequence[Mapping[str, float]]], block: int) -> list[str]:
    """Give the lines that set the ratios of a level beside those of its quieter rounds.

    Every pair of systems has a line, in the order and with the ratio its statement has,
    which is decided on the interval in blocks of `block` rounds in a row. A
    level of one system has no pair and no line, and one with too few rounds to split has
    one line that says so.
    """
    walls = {name: _walls(of_system) for name, of_system in samples.items()}
    if len(walls) < 2:
        return []
    rounds = len(next(iter(walls.values())))
    if rounds < _FEWEST_TO_SPLIT:
        return [f"  - Too few rounds were kept to split them: {rounds}."]
    quieter = _quieter_half(samples)
    of_quieter = {name: [of_system[at] for at in quieter] for name, of_system in walls.items()}
    lines = []
    for pair in combinations(walls, 2):
        first, second = _named_first(*pair, walls, block)
        lines.append(
            f"  - {first} against {second}: the ratio of the medians was "
            f"{median_ratio(walls[second], walls[first]):.3f} over all {rounds} kept rounds, "
            f"and {median_ratio(of_quieter[second], of_quieter[first]):.3f} over the quieter "
            f"{len(quieter)}."
        )
    return lines


def _quieter_half(samples: Mapping[str, Sequence[Mapping[str, float]]]) -> list[int]:
    """Give the places of the rounds of a level in which the rest of the machine did least.

    The load of a round is the mean of the cores the rest of the machine kept busy during
    its samples. The rounds are put in the order of their load, the least first and the
    earlier first of two that are equal, and the first half of them is given, rounded up.
    """
    loads = [
        statistics.fmean(_cores(sample) for sample in of_round)
        for of_round in zip(*samples.values(), strict=True)
    ]
    by_load = sorted(range(len(loads)), key=loads.__getitem__)
    return by_load[: (len(loads) + 1) // 2]


def _cores(sample: Mapping[str, float]) -> float:
    """Give the cores the rest of the machine kept busy during a sample."""
    return sample["rest_cpu_seconds"] / sample["wall_seconds"]


def _notes(document: Mapping[str, Any]) -> list[str]:
    """Give the closing list of what the figures do and do not say, as far as it applies."""
    levels = document["levels"]
    notes = [
        "The figures are for this machine. They say nothing about another one.",
        "An interval describes this run. Rounds close in time are alike when other work on "
        "the machine comes and goes, and the intervals allow for that by drawing the rounds "
        "in blocks of rounds in a row. They allow for only part of it: where rounds were much "
        "alike, the intervals, those of the ratios too, are still narrower than the truth.",
        "CPU seconds are in the results file and not here: they do not count work done on "
        "the GPU, and no claim is made from them.",
    ]
    if not document["audio"]["real_tracks"]:
        notes.append(
            "The audio is generated noise. Decoding MP3 and AAC costs about the same for it "
            "as for music. The lengths of the files give 119, 240 and 361 patches, which "
            "suits Essentia's fixed batches of 64 slightly."
            + (
                " The cosines of the check for one track at a time are for noise as well, and "
                "do not carry over to music."
                if "track" in levels
                else ""
            )
        )
    if "track" in levels or "bulk" in levels:
        notes.append(
            "Essentia's loader ran at its fastest resampling setting, which was chosen in "
            "its favour: it makes Essentia faster. It also changes Essentia's vectors, by an "
            "amount that depends on the audio: the check of the level gives the cosines at "
            "both settings."
        )
    if "bulk" in levels:
        notes.append(
            "The bulk level counts every process from its start to its end, so starting up "
            "and loading the model are inside its figures."
        )
    return ["## How to read these numbers", "", *(f"- {note}" for note in notes)]


def _table(rows: Sequence[Sequence[str]]) -> list[str]:
    """Lay rows out as a Markdown table whose columns also line up as plain text.

    The first row is the heading. The first column is set to the left, the others to the
    right.
    """
    widths = [max(len(cell) for cell in column) for column in zip(*rows, strict=True)]
    heading, *others = (
        "| "
        + " | ".join(
            cell.ljust(width) if place == 0 else cell.rjust(width)
            for place, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        + " |"
        for row in rows
    )
    rule = "|".join(
        ":" + "-" * (width + 1) if place == 0 else "-" * (width + 1) + ":"
        for place, width in enumerate(widths)
    )
    return [heading, f"|{rule}|", *others]


def _machine(found: Mapping[str, Any]) -> str:
    """Name the machine of an environment as a statement does: its chip, then its model."""
    chip, model = found["chip"], found["machine_model"]
    named = "machine whose chip is not known" if chip is None else chip
    article = "an" if named[:1] in "AEIOUaeiou" else "a"
    return f"{article} {named} ({'model not known' if model is None else model})"


def _commit(found: Mapping[str, Any]) -> str:
    """Name the commit of an environment by the start of its hash, and say if more was run."""
    if found["commit"] is None:
        return _NOT_KNOWN
    changed = ", with uncommitted changes" if found["uncommitted_changes"] else ""
    return f"{found['commit'][:_SHORT_HASH]}{changed}"


def _files(names: Sequence[str]) -> str:
    """Say how many files there are, and which, when they are few enough to spell out."""
    count = _counted(len(names), "file")
    return f"{count} ({', '.join(names)})" if len(names) <= _SPELLED_OUT else count


def _counted(number: int, noun: str) -> str:
    """Write a number of things, with the noun in the plural unless there is one of them."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _figure(value: float) -> str:
    """Write a figure of a table with about four digits that count."""
    if value >= 1000:
        return f"{value:,.0f}"
    if value >= 100:
        return f"{value:.1f}"
    if value >= 10:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _rounded_up(value: float) -> str:
    """Write a figure that nothing was above with two digits that count, and never too low.

    The figure is taken as a results file writes it, and what is cut off rounds it up.
    """
    written = Decimal(str(value))
    kept = written.quantize(Decimal(1).scaleb(written.adjusted() - 1), rounding=ROUND_CEILING)
    return f"{float(kept):.1e}"


def _rounded_down(value: float) -> str:
    """Write a figure that nothing was under with four decimals, and never too high.

    The figure is taken as a results file writes it, and what is cut off rounds it down.
    """
    return f"{Decimal(str(value)).quantize(Decimal('0.0001'), rounding=ROUND_FLOOR):f}"


def _known(value: object) -> str:
    """Write a field of the environment, or that it is not known when it is null."""
    return _NOT_KNOWN if value is None else str(value)


def _walls(samples: Sequence[Mapping[str, float]]) -> list[float]:
    """Give the wall seconds of each sample, which is what the statistics are taken of."""
    return [sample["wall_seconds"] for sample in samples]


def _block(rounds: Rounds[Sample]) -> int:
    """Give how many rounds in a row a block of the bootstrap takes for the kept rounds."""
    return block_length(len(rounds.orders))


def _sweep(tuning: Tuning) -> dict[str, Any]:
    """Give the part of a level that holds its tuning: what it tried, measured and chose."""
    return {
        "tried": {
            system: [
                {"settings": _plain(settings), "samples": name} for name, settings in points.items()
            ]
            for system, points in tuning.tried.items()
        },
        "limits": _plain(tuning.limits),
        **_measured(tuning.rounds),
        "chosen": _plain(tuning.chosen),
    }


def _measured(rounds: Rounds[Sample]) -> dict[str, Any]:
    """Give every sample of the kept rounds by its system, and the order of every round."""
    return {
        "samples": {
            name: [asdict(sample) for sample in samples] for name, samples in rounds.samples.items()
        },
        "orders": [list(order) for order in rounds.orders],
    }


def _names(files: Sequence[AudioFile]) -> list[str]:
    """Give what a report calls each file, which is never its path."""
    return [file.name for file in files]


def _plain(value: object) -> Any:
    """Turn a value into plain data, through everything it holds.

    A mapping becomes a dictionary with text for its keys, a list or a tuple becomes a list,
    and a path becomes its name, without its folder.

    Raises:
        TypeError: If something in it is none of those, nor text, a number, true, false or
            null.
    """
    if value is None or isinstance(value, str | int | float):
        return value
    if isinstance(value, Path):
        return value.name
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    raise TypeError(f"{value!r} cannot be written to a results file")


def _moment(time: datetime) -> str:
    """Write a time to the second in ISO 8601, with its offset from UTC."""
    if time.utcoffset() is None:
        raise ValueError(f"the time {time.isoformat()} does not have its offset from UTC")
    return time.isoformat(timespec="seconds")


def _ask(run: Runner, arguments: Sequence[str]) -> str | None:
    """Give what a program wrote, without the space around it, or null when it gave nothing.

    A program that is not there or that fails gave nothing.
    """
    return _written(run, arguments) or None


def _written(run: Runner, arguments: Sequence[str]) -> str | None:
    """Give what a program wrote, without the space around it, or null when it did not run.

    A program that is not there or that fails did not run. One that ran and wrote nothing
    gives empty text.
    """
    try:
        return run(arguments).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _whole(text: str | None) -> int | None:
    """Read a whole number that was written in digits, or give null for anything else."""
    return int(text) if text is not None and text.isdecimal() else None


def _version_of(version: Callable[[str], str], name: str) -> str | None:
    """Give the version of a package, or null when it is not installed."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _hashed(path: Path) -> dict[str, str]:
    """Give the name of a file and the SHA-256 of what it holds."""
    return {"name": path.name, "sha256": sha256_of(path)}
