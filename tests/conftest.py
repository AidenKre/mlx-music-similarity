"""Helpers shared by all the tests.

Test files cannot import from one another, so what they share is handed out by pytest: a
test names a helper as one of its arguments and is given it. A helper that is a function is
a fixture whose value is that function, which the test then calls.

Helpers that only the tests of one folder need are in the `conftest.py` of that folder.

The helpers come in four groups, in this order:

- Stand-ins, which replace something the package relies on, so that no test depends on file
  modes or on what is installed on the machine.
- Readers, which tell a test something about a value that the value does not show by itself.
- Methods, which give an analysis method that needs no model, the means to register one, and
  a way to have something called at the start of one of its steps.
- Threads, which let a test make a call on a thread of its own.
"""

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass

import mlx.core as mx
import pytest

from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.errors import AnalysisError
from mlx_music_similarity.methods import _base
from mlx_music_similarity.methods._base import Method

# How long the wait for a thread to end may take once a test is over, in seconds. A thread
# ends in a moment unless the test or the code it tests is broken, so this only decides how
# soon that shows.
TIMEOUT = 10.0


# Stand-ins.


@pytest.fixture
def make_every_file_unreadable(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Give a switch that makes every file count as unreadable from the moment it is called.

    It replaces the readability check, so that no test depends on file modes.
    """

    def switch() -> None:
        monkeypatch.setattr("mlx_music_similarity._files.is_readable", lambda path: False)

    return switch


@pytest.fixture
def put_ffmpeg_at(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None], None]:
    """Give a switch that decides what a search of the system path for ffmpeg finds.

    Called with a location, it makes ffmpeg count as installed there, and called with None it
    makes ffmpeg count as missing. It replaces the search, so that no test depends on what is
    installed on the machine. The search finds nothing under any other name.
    """

    def switch(location: str | None) -> None:
        def which(name: str) -> str | None:
            return location if name == "ffmpeg" else None

        monkeypatch.setattr("mlx_music_similarity.audio._ffmpeg.which", which)

    return switch


# Readers.


@pytest.fixture
def is_evaluated() -> Callable[[mx.array], bool]:
    """Give a function that tells whether an array holds its values already.

    The function does not make MLX work the values out, so a test can use it to see whether
    something else did.
    """

    def is_evaluated(array: mx.array) -> bool:
        try:
            # MLX only tells the size of the memory behind an array that has been evaluated.
            mx.get_array_buffer_size(array)
        except ValueError:
            return False
        return True

    return is_evaluated


# Methods.


@dataclass(frozen=True, kw_only=True)
class FakeMethod(Method):
    """A method that needs no model and no weights, with sums a test can do by hand.

    The vector of a track is `scale` times the mean of its slices of `length` samples.
    """

    length: int
    scale: float

    def prepare(self, samples: mx.array) -> mx.array:
        """Cut the samples into slices of `length`, leaving out what is over at the end."""
        count = samples.shape[0] // self.length
        return samples[: count * self.length].reshape(count, self.length)

    def compute(self, items: mx.array) -> mx.array:
        """Multiply every value by `scale`."""
        return items * self.scale

    def combine(self, results: mx.array) -> mx.array:
        """Take the mean of the results, value by value."""
        return results.mean(axis=0)


@dataclass(frozen=True, kw_only=True)
class ChoosyFakeMethod(FakeMethod):
    """The same method, except that it turns away a track with fewer than `shortest` samples.

    It tells without working anything out, since the shape of an array is known before its
    values are.
    """

    shortest: int

    def prepare(self, samples: mx.array) -> mx.array:
        """Cut the samples into slices as before, unless there are too few of them."""
        count = samples.shape[0]
        if count < self.shortest:
            raise AnalysisError(
                f"a track needs at least {self.shortest} samples, and this one has {count}"
            )
        return super().prepare(samples)


@pytest.fixture
def fake_method() -> Callable[..., Method]:
    """Give a function that returns a stand-in for an analysis method, set up as asked.

    The stand-in takes mono samples at 8000 a second. It cuts them into slices of `length`
    samples, leaving out what is over at the end, multiplies each slice by `scale`, and
    gives a track the mean of its slices as its vector, so a vector has `length` values.
    `length` and `scale` are its settings. Every argument is given by name, and one that is
    left out keeps the value below.

    Given `shortest`, the stand-in also turns away a track with fewer samples than that: its
    prepare step raises `AnalysisError` for one. `shortest` is then a third setting.
    """

    def fake_method(
        *,
        name: str = "fake",
        version: int = 1,
        length: int = 3,
        scale: float = 2.0,
        batch_size: int = 8,
        shortest: int | None = None,
    ) -> Method:
        audio = AudioSpec(sample_rate=8_000, channels=1)
        if shortest is None:
            return FakeMethod(
                name=name,
                version=version,
                audio=audio,
                batch_size=batch_size,
                length=length,
                scale=scale,
            )
        return ChoosyFakeMethod(
            name=name,
            version=version,
            audio=audio,
            batch_size=batch_size,
            length=length,
            scale=scale,
            shortest=shortest,
        )

    return fake_method


@pytest.fixture
def before_step(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[str, Callable[[mx.array], object]], None]:
    """Give a function that puts a hook at the start of a step of the stand-in method.

    It takes the name of the step, "prepare" or "compute", and the hook. From then on, until
    the test ends, the hook is called with what the step was given, on the thread calling the
    step, before the step does its work. What the hook raises is raised in place of the step.

    The hook is on every stand-in that `fake_method` gives, whenever it was made. One made
    with `shortest` turns a track away before its prepare step gets as far as the hook.
    """

    def before_step(step: str, hook: Callable[[mx.array], object]) -> None:
        inner: Callable[[Method, mx.array], mx.array] = getattr(FakeMethod, step)

        def watched(self: Method, array: mx.array) -> mx.array:
            hook(array)
            return inner(self, array)

        monkeypatch.setattr(FakeMethod, step, watched)

    return before_step


@pytest.fixture
def register_method() -> Iterator[Callable[[str, Callable[[], Method]], None]]:
    """Give the function that registers a method under a name, for this test only.

    The names are kept for the whole process. So the names known when the test starts are
    put back when it ends, however it ends, and no test sees what another one registered.
    """
    before = dict(_base._makers)
    yield _base.register_method
    _base._makers.clear()
    _base._makers.update(before)


# Threads.


@pytest.fixture
def start_call() -> Iterator[Callable[[Callable[[], object]], Future[object]]]:
    """Give a function that makes a call on a thread of its own, and returns a future for it.

    The future is given what the call returned, or the error it raised. A test that expects
    the call to return asks the future for its result, which raises the error if there was
    one. A test that expects the call to raise asks the future for its exception, which is
    None if there was none. Either way the test gives a time limit, and fails if the call has
    not ended by then.

    Every thread started this way is joined when the test ends, however it ends.
    """
    threads: list[threading.Thread] = []

    def start_call(call: Callable[[], object]) -> Future[object]:
        future: Future[object] = Future()

        def run() -> None:
            try:
                future.set_result(call())
            except Exception as error:
                future.set_exception(error)

        # A thread that a broken test left waiting must not keep the test run from ending.
        thread = threading.Thread(target=run, daemon=True)
        threads.append(thread)
        thread.start()
        return future

    yield start_call
    for thread in threads:
        thread.join(TIMEOUT)
    assert not any(thread.is_alive() for thread in threads)
