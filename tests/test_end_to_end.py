"""The package used from one end to the other: tracks added, analysed, searched, saved, loaded.

This file is also the example of how the package is used. It goes through the public API
only, with the method the package uses when none is named, Discogs-EffNet, and not with a
stand-in for a method.

Two things cannot be real in a unit test, and helpers replace them:

- Decoding. No file here holds audio, and ffmpeg is not run. A stand-in gives each file the
  samples that the test made for it, as ffmpeg would give them: mono, at 16,000 a second.
- The weights. The ones the method was made for are not in the repository. A helper draws
  weights at random, after setting the seed, and writes them where the method looks for its
  file, in a cache folder inside the temporary folder of the test.

Everything else is what a user runs: the checks on the arguments, the look at the file of
weights before anything is decoded, the threads that prepare the tracks, the spectrogram,
the network, the batches, the store of vectors, the search and the file a library is saved in.

What weights drawn at random can show, and what they cannot. A network that was not trained
knows nothing about music, and its embeddings are tiny: a vector here is about 1e-11 long. A
score is the cosine of the angle between two vectors, which does not depend on how long they
are, and float32 holds numbers of that size, and their products, as precisely as it holds
larger ones. So the scores are sound numbers, and they follow the spectrogram: two tracks
whose spectrograms are nearly the same get nearly the same vector, and a track whose energy
is in other bands gets another. That is all the test with the two takes relies on, and it is
why the third tune is some octaves higher. When this was written, the two takes scored 0.98
with each other, and 0.51 and 0.47 with the third track. With weights from thirty other
seeds, the gap between those scores was never below 0.36.

So that test says that each track got the vector of its own audio, and that the search ranks
by the vectors. It says nothing about whether tracks that sound alike to a person are found,
which only the real weights can show. Smaller differences are not told apart reliably this
way: another tune in the same octaves scored 0.90 with the first take, and with some seeds
that was more than the first take scored with a copy of itself that had a faint tone added
in a band that was empty. Nothing is asserted here about differences like those.
"""

import math
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from mlx_music_similarity import Library, Match
from mlx_music_similarity.methods import DiscogsEffnet

# The type of the helper that the conftest file hands out.
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]

# A vector is saved and loaded value for value, so the scores should come back as they were.
# This allows for the sums being taken in another order after a load, and for nothing else:
# a score is worked out in float32, whose rounding is more than ten times finer than this.
TOLERANCE = 1e-6

SAMPLE_RATE = 16_000
# Thirty seconds are 29 of the patches that the network reads, so the three tracks make 87.
# The method computes 64 patches at a time: the tracks fill one batch and part of a second,
# and at least one of them has patches in both.
TRACK_SAMPLES = 30 * SAMPLE_RATE
# A tune holds each of its notes for half a second.
NOTE_SAMPLES = SAMPLE_RATE // 2

# The notes of two tunes, as pitches in hertz. The second is two to three octaves above the
# first, so the two have their energy in different bands of a spectrogram.
LOW_TUNE = [261.63, 329.63, 392.00, 523.25]
HIGH_TUNE = [1760.00, 1396.91, 2093.00, 1174.66, 2637.02]

# The key of each track and the name of its file, in the order the tracks are added in. The
# other song is between the two takes: tracks with the same score are returned in this order,
# so a search that could not tell the three apart would put it before the second take.
FILES = {
    "first take": "first-take.flac",
    "other song": "other-song.flac",
    "second take": "second-take.flac",
}
KEYS = list(FILES)

# How far the score of the best match has to be above the next one for the two takes to count
# as found, and not as put first by rounding. The gap that was measured is given at the top
# of the file. It is more than three times this with every seed that was tried.
CLEAR_GAP = 0.1


def tune(notes: list[float], *, peak: float, skipped: int = 0) -> list[float]:
    """Return thirty seconds of a tune, as the samples that decoding a recording of it gives.

    The tune plays each of `notes` in turn for half a second, over and over, as a steady
    tone whose samples reach `peak`. Full scale is 1. The first `skipped` samples are left
    out and as many are added at the end, as when a recording starts a moment late.
    """
    return [
        peak
        * math.sin(
            2.0 * math.pi * notes[(moment // NOTE_SAMPLES) % len(notes)] * moment / SAMPLE_RATE
        )
        for moment in range(skipped, skipped + TRACK_SAMPLES)
    ]


@pytest.fixture(scope="module")
def recordings() -> dict[str, list[float]]:
    """What decoding gives for each of the three files, under the name of the file.

    Two are takes of one tune, with a small difference: the second is quieter and starts a
    tenth of a second late. The third is another tune, far higher. Nothing is drawn at
    random. They are made once for all the tests here, since no test changes them.
    """
    return {
        "first-take.flac": tune(LOW_TUNE, peak=0.5),
        "other-song.flac": tune(HIGH_TUNE, peak=0.5),
        "second-take.flac": tune(LOW_TUNE, peak=0.4, skipped=SAMPLE_RATE // 10),
    }


@pytest.fixture(params=[1, 3], ids=["one worker", "three workers"])
def workers(request: pytest.FixtureRequest) -> int:
    """How many tracks an analysis decodes at once: every test is run with one and with three."""
    count: int = request.param
    return count


@pytest.fixture
def library(
    tmp_path: Path,
    recordings: dict[str, list[float]],
    decode_as: DecodeAs,
    discogs_effnet_weights: object,
) -> Library:
    """A library that the three tracks were added to, with all that an analysis needs in place.

    The files are empty: adding a track looks for its file and does not open it, and the
    stand-in for decoding gives each one its samples. The weights drawn at random are in the
    cache folder by the time this runs.
    """
    decode_as(recordings)
    music = tmp_path / "music"
    music.mkdir()
    for name in FILES.values():
        (music / name).touch()

    library = Library()
    # One track by itself, and then the other two in one call.
    library.add_track(music / "first-take.flac", key="first take")
    library.add_tracks(
        {"other song": music / "other-song.flac", "second take": music / "second-take.flac"}
    )
    return library


@pytest.fixture
def analysed(library: Library, workers: int) -> Library:
    """The library once its tracks were analysed, with the method the package uses by default."""
    library.analyze(workers=workers)
    return library


def matches_of(library: Library) -> dict[str | int, list[Match]]:
    """Return what `similar` gives for each track of a library, under the key of the track."""
    return {key: library.similar(key) for key in library}


def test_analysis_reports_all_three_tracks_as_analysed_and_none_as_failed(
    library: Library, workers: int
) -> None:
    report = library.analyze(workers=workers)

    # In the order the tracks were added in, whichever of them was finished first.
    assert report.analyzed == KEYS
    assert report.failed == {}


def test_no_track_is_pending_once_the_library_is_analysed(analysed: Library) -> None:
    assert analysed.pending() == {}


def test_method_of_the_analysed_library_is_discogs_effnet_with_its_default_setting(
    analysed: Library,
) -> None:
    assert analysed.method == DiscogsEffnet()


def test_each_track_is_matched_with_the_other_two_best_first(analysed: Library) -> None:
    for key, matches in matches_of(analysed).items():
        assert sorted(match.key for match in matches) == sorted(set(KEYS) - {key})
        assert matches[0].score >= matches[1].score


def test_every_score_is_a_possible_cosine(analysed: Library) -> None:
    # The package promises no range for a score. As it is now, a score is the cosine of the
    # angle between two vectors, which the tests of `similar` pin with vectors written by
    # hand. Here the vectors are those of the real method, whose values are tiny, and a
    # score that is not a number would fail this as one out of range does.
    scores = [match.score for matches in matches_of(analysed).values() for match in matches]

    assert len(scores) == 6
    assert all(-1.0 - TOLERANCE <= score <= 1.0 + TOLERANCE for score in scores)


@pytest.mark.parametrize(
    ("take", "other_take"),
    [("first take", "second take"), ("second take", "first take")],
    ids=["the second for the first", "the first for the second"],
)
def test_other_take_of_a_tune_is_its_best_match_by_a_clear_gap(
    analysed: Library, take: str, other_take: str
) -> None:
    # The top of the file says what this shows with weights drawn at random.
    best, next_best = analysed.similar(take)

    assert best.key == other_take
    assert next_best.key == "other song"
    assert best.score - next_best.score > CLEAR_GAP


def test_asking_for_one_match_gives_the_best_one(analysed: Library) -> None:
    [match] = analysed.similar("first take", k=1)

    assert match.key == "second take"


def test_loaded_library_has_the_tracks_and_the_method_of_the_saved_one(
    analysed: Library, tmp_path: Path
) -> None:
    analysed.save(tmp_path / "library.mms")

    loaded = Library.load(tmp_path / "library.mms")

    assert list(loaded) == KEYS
    assert [loaded.get_path(key) for key in KEYS] == [analysed.get_path(key) for key in KEYS]
    assert loaded.pending() == {}
    assert loaded.method == DiscogsEffnet()


def test_loaded_library_gives_the_matches_of_the_saved_one(
    analysed: Library, tmp_path: Path
) -> None:
    before = matches_of(analysed)
    analysed.save(tmp_path / "library.mms")

    after = matches_of(Library.load(tmp_path / "library.mms"))

    for key in KEYS:
        assert [match.key for match in after[key]] == [match.key for match in before[key]]
        assert [match.score for match in after[key]] == pytest.approx(
            [match.score for match in before[key]], abs=TOLERANCE
        )
