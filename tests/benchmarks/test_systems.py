"""The parts of the systems that need none of the libraries: the checks, and the child process.

No network is run and no process is started. What starts the child process of a bulk sample
is a stand-in: it gives back the end of a process that never ran.
"""

import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchmarks._audio import AudioFile, default_set, file_name
from benchmarks._systems import (
    COSINE_LIMIT,
    ESSENTIA,
    ESSENTIA_THREADS,
    ESSENTIA_TIMED_QUALITY,
    TIMED_COSINE_LIMIT,
    Disagreement,
    System,
    best_point,
    bulk_child,
    bulk_child_arguments,
    cosine,
    essentia_settings,
    essentia_threads,
    essentia_vectors,
    full_batches,
    network_systems,
    one_of_each_kind,
    onnxruntime_cpu,
    onnxruntime_threads,
    refuse_disagreement,
    refuse_low_cosines,
    require_provider,
    run_child,
    use_essentia_threads,
)
from benchmarks._timing import Sample

# Comparisons of floats that should agree but for rounding.
TOLERANCE = 1e-9


# --- Batches ---


def test_full_batches_are_the_patches_in_order_so_many_at_a_time() -> None:
    assert full_batches([1, 2, 3, 4, 5, 6], 2) == [[1, 2], [3, 4], [5, 6]]


def test_patches_that_do_not_fill_the_last_batch_are_refused() -> None:
    with pytest.raises(ValueError, match="5 patches"):
        full_batches([1, 2, 3, 4, 5], 2)


# --- Agreement ---


def test_systems_that_differ_by_no_more_than_the_limit_are_let_through() -> None:
    refuse_disagreement({"essentia": 1.5e-6, "onnx": 1e-3}, limit=1e-3)


def test_a_system_that_differs_by_more_than_the_limit_is_refused_by_name() -> None:
    with pytest.raises(RuntimeError, match="onnx"):
        refuse_disagreement({"essentia": 1.5e-6, "onnx": 2e-3}, limit=1e-3)


def test_a_difference_that_is_not_a_number_is_refused() -> None:
    with pytest.raises(RuntimeError, match="essentia"):
        refuse_disagreement({"essentia": float("nan")}, limit=1e-3)


def test_systems_that_differ_are_refused_as_a_disagreement() -> None:
    with pytest.raises(Disagreement):
        refuse_disagreement({"onnx": 2e-3}, limit=1e-3)


# --- The provider ONNX Runtime runs with ---


@pytest.mark.parametrize(
    "providers",
    [["CoreMLExecutionProvider", "CPUExecutionProvider"], ["CoreMLExecutionProvider"]],
)
def test_a_session_whose_first_provider_is_the_one_asked_for_is_let_through(
    providers: Sequence[str],
) -> None:
    require_provider(providers, "CoreMLExecutionProvider")


@pytest.mark.parametrize("providers", [["CPUExecutionProvider"], []])
def test_a_session_that_fell_back_to_another_provider_is_refused(
    providers: Sequence[str],
) -> None:
    with pytest.raises(RuntimeError, match="CoreMLExecutionProvider"):
        require_provider(providers, "CoreMLExecutionProvider")


# --- The threads of ONNX Runtime ---


def test_the_threads_of_a_session_are_recorded_as_its_options_report_them() -> None:
    settings = onnxruntime_threads(intra_op=4, inter_op=1)

    assert settings["intra_op_num_threads"] == 4
    assert settings["inter_op_num_threads"] == 1


def test_the_threads_of_a_session_say_that_zero_leaves_the_number_to_onnx_runtime() -> None:
    settings = onnxruntime_threads(intra_op=0, inter_op=0)

    assert settings["intra_op_num_threads"] == 0
    assert "0 is ONNX Runtime's default" in str(settings["num_threads_note"])


class FakeOnnxRuntime:
    """Stands in for ONNX Runtime: a session is made with the options and providers given.

    Attributes:
        sessions: The options of every session that was made, in order.
    """

    def __init__(self) -> None:
        self.sessions: list[SimpleNamespace] = []

    def SessionOptions(self) -> SimpleNamespace:
        return SimpleNamespace(intra_op_num_threads=0, inter_op_num_threads=0)

    def InferenceSession(
        self, model: str, *, sess_options: SimpleNamespace, providers: list[Any]
    ) -> SimpleNamespace:
        self.sessions.append(sess_options)
        first = providers[0]
        return SimpleNamespace(
            get_providers=lambda: [first if isinstance(first, str) else first[0]],
            get_session_options=lambda: sess_options,
        )


def with_fake_onnxruntime(monkeypatch: pytest.MonkeyPatch) -> FakeOnnxRuntime:
    """Put a stand-in for ONNX Runtime where the systems load it, and give it."""
    fake = FakeOnnxRuntime()
    monkeypatch.setattr("benchmarks._systems._library", {"onnxruntime": fake}.__getitem__)
    monkeypatch.setattr("benchmarks._systems.version", lambda name: "1.0")
    return fake


def test_onnx_runtime_on_the_cpu_is_given_the_threads_asked_for_and_records_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = with_fake_onnxruntime(monkeypatch)

    system = onnxruntime_cpu(Path("model.onnx"), 4)

    assert [options.intra_op_num_threads for options in fake.sessions] == [4]
    assert system.settings["intra_op_num_threads"] == 4


def test_the_systems_of_the_network_record_the_threads_they_were_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with_fake_onnxruntime(monkeypatch)
    monkeypatch.setattr("benchmarks._systems._this_package", lambda: System("mlx", {}, print))
    essentia = System(ESSENTIA, {"threads": 6}, print)
    monkeypatch.setattr("benchmarks._systems._essentia", lambda graph: essentia)

    systems = network_systems(Path("model.onnx"), Path("model.pb"), onnxruntime_threads=4)

    settings = {system.name: system.settings for system in systems}
    assert settings["onnxruntime-cpu"]["intra_op_num_threads"] == 4
    # Core ML has no threads of its own to set: its session is left at ONNX Runtime's default.
    assert settings["onnxruntime-coreml"]["intra_op_num_threads"] == 0
    assert "Core ML has no setting for threads" in str(
        settings["onnxruntime-coreml"]["threads_note"]
    )


def test_essentia_at_the_level_of_the_network_records_the_threads_this_process_told_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    libraries = {**fake_essentia([]), "onnxruntime": FakeOnnxRuntime()}
    monkeypatch.setattr("benchmarks._systems._library", libraries.__getitem__)
    monkeypatch.setattr("benchmarks._systems.version", lambda name: "1.0")
    monkeypatch.setattr("benchmarks._systems._this_package", lambda: System("mlx", {}, print))
    monkeypatch.setenv(ESSENTIA_THREADS, "6")

    systems = network_systems(Path("model.onnx"), Path("model.pb"), onnxruntime_threads=4)

    (essentia,) = [system for system in systems if system.name == ESSENTIA]
    assert essentia.settings["threads"] == 6


# --- The files that are measured one at a time ---


def audio_file(name: str, seconds: float) -> AudioFile:
    """Give the record of a file that is not there, of the format its name ends in."""
    return AudioFile(Path(name), "", name.rsplit(".", 1)[1], seconds, name)


def generated_set() -> list[AudioFile]:
    """Give the records of the set the benchmark generates, in its order, with no file made."""
    return [audio_file(file_name(recipe), float(recipe.seconds)) for recipe in default_set()]


def test_one_file_of_every_length_and_format_is_chosen_from_the_generated_set() -> None:
    chosen = one_of_each_kind(generated_set())

    assert len(chosen) == 6
    assert {(file.seconds, file.format) for file in chosen} == {
        (seconds, extension) for seconds in (120.0, 240.0, 360.0) for extension in ("mp3", "m4a")
    }


def test_the_file_chosen_of_a_kind_in_the_generated_set_has_the_lowest_seed() -> None:
    chosen = one_of_each_kind(generated_set())

    assert all("seed0" in file.path.name for file in chosen)


def test_the_file_chosen_of_a_kind_is_the_first_of_it_and_the_order_is_kept() -> None:
    files = [
        audio_file("a.mp3", 240.0),
        audio_file("b.m4a", 120.0),
        audio_file("c.mp3", 240.0),
        audio_file("d.mp3", 120.0),
        audio_file("e.m4a", 120.0),
    ]

    chosen = one_of_each_kind(files)

    assert [file.path.name for file in chosen] == ["a.mp3", "b.m4a", "d.mp3"]


# --- The cosine between two systems' vectors of a track ---


def test_the_cosine_of_vectors_that_point_the_same_way_is_one_whatever_their_lengths() -> None:
    assert cosine([1.0, 2.0, 2.0], [2.0, 4.0, 4.0]) == pytest.approx(1.0, abs=TOLERANCE)


def test_the_cosine_of_vectors_at_a_right_angle_is_zero() -> None:
    assert cosine([1.0, 0.0], [0.0, 5.0]) == pytest.approx(0.0, abs=TOLERANCE)


def test_the_cosine_is_the_dot_product_over_the_product_of_the_lengths() -> None:
    # The lengths are 5 and 1, and the dot product is 3.
    assert cosine([3.0, 4.0], [1.0, 0.0]) == pytest.approx(0.6, abs=TOLERANCE)


def test_cosines_that_are_not_under_the_limit_are_let_through() -> None:
    refuse_low_cosines({"a.mp3": 0.996, "b.m4a": 0.98}, limit=0.98, resample_quality=1)


def test_a_cosine_under_the_limit_is_refused_by_the_name_of_its_file() -> None:
    with pytest.raises(RuntimeError, match=r"b\.m4a"):
        refuse_low_cosines({"a.mp3": 0.996, "b.m4a": 0.97}, limit=0.98, resample_quality=1)


def test_a_cosine_that_is_not_a_number_is_refused() -> None:
    with pytest.raises(RuntimeError, match=r"a\.mp3"):
        refuse_low_cosines({"a.mp3": float("nan")}, limit=0.98, resample_quality=1)


def test_low_cosines_are_refused_as_a_disagreement() -> None:
    with pytest.raises(Disagreement):
        refuse_low_cosines({"a.mp3": 0.5}, limit=0.98, resample_quality=1)


def test_a_refusal_of_low_cosines_says_which_setting_of_the_loader_they_were_taken_at() -> None:
    with pytest.raises(Disagreement, match="resampleQuality=4"):
        refuse_low_cosines({"a.mp3": 0.5}, limit=0.9, resample_quality=4)


def test_the_cosine_at_the_default_setting_of_the_loader_may_not_be_under_0_95() -> None:
    assert pytest.approx(0.95, abs=TOLERANCE) == COSINE_LIMIT


def test_the_cosine_at_the_setting_that_is_timed_may_not_be_under_0_9() -> None:
    assert pytest.approx(0.9, abs=TOLERANCE) == TIMED_COSINE_LIMIT


# --- The setting Essentia's loader is timed at ---


class Embeddings:
    """Stands in for the embeddings Essentia's predictor gives: only their mean is asked for."""

    def mean(self, axis: int) -> str:
        return "the vector of the track"


def fake_essentia(loaders: list[dict[str, object]]) -> dict[str, SimpleNamespace]:
    """Stand in for Essentia's two modules, by their names. Nothing is loaded or computed.

    Every loader that is made adds the settings it was made with to `loaders`.
    """

    def loader(**settings: object) -> Callable[[], str]:
        loaders.append(settings)
        return lambda: "the audio of the track"

    def predictor(**settings: object) -> Callable[[str], Embeddings]:
        return lambda audio: Embeddings()

    return {
        "essentia": SimpleNamespace(log=SimpleNamespace()),
        "essentia.standard": SimpleNamespace(
            TensorflowPredictEffnetDiscogs=predictor, TensorflowPredict=predictor, MonoLoader=loader
        ),
    }


def test_essentia_loads_a_track_at_the_setting_that_is_timed_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaders: list[dict[str, object]] = []
    monkeypatch.setattr("benchmarks._systems._library", fake_essentia(loaders).__getitem__)

    essentia_vectors(Path("model.pb"))(Path("a.mp3"))

    # One track at a time and in bulk, what is timed is made without a setting: the record of
    # a level says that Essentia was timed at this one.
    assert [loader["resampleQuality"] for loader in loaders] == [ESSENTIA_TIMED_QUALITY]


def test_the_setting_of_essentias_loader_that_is_timed_is_the_fastest_of_its_five() -> None:
    # Essentia's resampling settings run from 0, the most exact, to 4, the fastest.
    assert ESSENTIA_TIMED_QUALITY == 4


# --- The child process of a bulk sample ---


def ending_with(
    status: int, errors: str = "", started: list[list[str]] | None = None
) -> Callable[[Sequence[str]], subprocess.CompletedProcess[str]]:
    """Give a stand-in for what starts a child: nothing runs, and this is how it ended.

    The argument list of every start is added to `started`, when that is given.
    """

    def start(arguments: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if started is not None:
            started.append(list(arguments))
        return subprocess.CompletedProcess(list(arguments), status, stdout=None, stderr=errors)

    return start


def test_a_child_is_told_by_its_arguments_what_to_run_with_how_many_on_which_files() -> None:
    arguments = bulk_child_arguments(
        "python3.14",
        Path("benchmarks/run.py"),
        system="essentia",
        count=6,
        threads=2,
        essentia_graph=Path("model.pb"),
        files=[Path("a.mp3"), Path("b.m4a")],
    )

    assert arguments == [
        "python3.14",
        "benchmarks/run.py",
        "--bulk-child",
        "essentia",
        "6",
        "2",
        "model.pb",
        "a.mp3",
        "b.m4a",
    ]


def test_a_child_is_started_once_with_the_arguments_given() -> None:
    started: list[list[str]] = []

    run_child(["python", "run.py", "mlx"], start=ending_with(0, started=started))

    assert started == [["python", "run.py", "mlx"]]


def test_a_child_that_ends_well_is_no_error_whatever_it_wrote() -> None:
    run_child(["python", "run.py"], start=ending_with(0, "a warning of some library"))


def test_a_child_that_fails_is_an_error_that_shows_its_status_and_what_it_wrote() -> None:
    with pytest.raises(RuntimeError, match=r"status 3[\s\S]*only 23 of the 24 tracks"):
        run_child(["python", "run.py"], start=ending_with(3, "only 23 of the 24 tracks"))


def test_a_child_for_essentia_sets_its_threads_before_it_analyses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Whatever the variable was, the test leaves it as it found it.
    monkeypatch.setenv(ESSENTIA_THREADS, "99")
    seen: list[str | None] = []

    def analyse(paths: Sequence[Path], processes: int, graph: Path) -> int:
        seen.append(os.environ.get(ESSENTIA_THREADS))
        return len(paths)

    monkeypatch.setattr("benchmarks._systems._bulk_with_essentia", analyse)

    bulk_child(["essentia", "6", "2", "model.pb", "a.mp3"])

    assert seen == ["2"]


# --- The threads of Essentia's TensorFlow ---


def test_essentia_is_told_its_threads_by_the_variable_tensorflow_reads() -> None:
    assert ESSENTIA_THREADS == "TF_NUM_INTRAOP_THREADS"


def test_the_threads_essentia_is_told_are_the_ones_it_is_said_to_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Whatever the variable was, the test leaves it as it found it.
    monkeypatch.setenv(ESSENTIA_THREADS, "99")

    use_essentia_threads(3)

    assert os.environ[ESSENTIA_THREADS] == "3"
    assert essentia_threads() == 3


def test_essentia_told_no_threads_uses_none_that_were_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ESSENTIA_THREADS, "99")
    monkeypatch.delenv(ESSENTIA_THREADS)

    assert essentia_threads() is None


def test_the_settings_of_essentia_record_the_threads_it_was_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmarks._systems.version", lambda name: "2.1b6")

    settings = essentia_settings(Path("model.pb"), processes=6, threads=2)

    assert settings["processes"] == 6
    assert settings["threads"] == 2
    assert "TF_NUM_INTRAOP_THREADS" in str(settings["threads_note"])


def test_essentia_told_no_threads_is_recorded_with_one_for_every_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmarks._systems.version", lambda name: "2.1b6")

    settings = essentia_settings(Path("model.pb"), processes=1, threads=None)

    assert settings["threads"] == os.cpu_count()
    assert "default" in str(settings["threads_note"])


# --- The best point of a sweep ---


def walls(*seconds: float) -> list[Sample]:
    """Give samples with these wall seconds, and nothing on the other two readers."""
    return [Sample(wall, 0.0, 0.0) for wall in seconds]


def test_the_best_point_of_a_sweep_has_the_lowest_median_wall_seconds() -> None:
    samples = {1: walls(9.0, 9.5, 9.2), 4: walls(3.0, 3.4, 3.1), 8: walls(3.5, 3.6, 3.7)}

    assert best_point(samples) == 4


def test_the_best_point_goes_by_the_median_and_not_by_the_fastest_sample() -> None:
    samples = {2: walls(1.0, 6.0, 6.5), 4: walls(4.0, 4.2, 9.0)}

    assert best_point(samples) == 4


def test_of_points_with_the_same_median_the_first_is_the_best() -> None:
    samples = {2: walls(3.0, 4.0, 5.0), 4: walls(1.0, 4.0, 9.0), 1: walls(4.0, 4.0, 4.0)}

    assert best_point(samples) == 2
