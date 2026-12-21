"""The weights of Discogs-EffNet: the file the method declares, and the network read from it.

No test here has the weights the method was made for, and none uses the network or decodes
anything. Every file of weights is made by a test, from the parameters of a network whose
weights were drawn at random, and is written into the temporary folder of the test or into
the cache folder inside it, which every test is given.

The tests come in six groups, in this order:

- What the method declares: its one file, and what a user is told before it is fetched.
- A file that fits, read by the function that reads a file wherever it is.
- Files that do not fit, and files that are no files of weights at all.
- The one network that is kept.
- The method by itself, with its file in the cache and without.
- The method in a library, which looks for the file before it decodes anything.
"""

import gc
import re
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity import Library, MissingWeightsError
from mlx_music_similarity._mlx import flattened_parameters, to_float, to_list
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.library import _library
from mlx_music_similarity.methods import DiscogsEffnet
from mlx_music_similarity.methods._assets import missing_files
from mlx_music_similarity.methods._base import (
    DEFAULT_METHOD_NAME,
    Method,
    find_method,
    rebuild_method,
)
from mlx_music_similarity.methods.discogs_effnet._method import _network
from mlx_music_similarity.methods.discogs_effnet._weights import kept_network, load_network
from mlx_music_similarity.nn._efficientnet import EfficientNetB0
from mlx_music_similarity.pipeline._runner import Decoder

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]
type StartCall = Callable[[Callable[[], object]], Future[object]]
type SomePatches = Callable[[int], mx.array]
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment, so this only decides how soon a broken test fails.
TIMEOUT = 60.0

# What the method declares about its file.
FILE = "discogs-effnet-bs64-1.safetensors"
ADDRESS = (
    "https://github.com/AidenKre/mlx-discogs-effnet/releases/download/v1/"
    "discogs-effnet-bs64-1.safetensors"
)

# The seed of the weights drawn at random here. What draws them sets it first.
SEED = 0

# A file keeps every float32 value of a weight as it is, so a network that was loaded makes
# the same sums of the same numbers as the one that was saved, and the two were seen to give
# the same embeddings to the last digit. The tolerance is there in case MLX takes the sums in
# another order: it allows two embeddings to be apart by this part of the largest value among
# them, whatever its sign, which is ten times what float32 keeps. A network with weights
# from another draw gives embeddings that are further apart than that largest value.
RELATIVE_TOLERANCE = 1e-5
# The values written by hand below are whole numbers up to 162, which float32 holds exactly,
# and a file returns them as they are. So this only allows for rounding in the comparison.
EXACT_TOLERANCE = 1e-6

# A parameter from the middle of the network, for a file to lack.
LEFT_OUT = "blocks.3.project.conv.bias"
# An array the network has no place for: the layer that turns an embedding into the
# probabilities of 400 styles, which the network of this package ends before.
TOO_MANY = "classifier.weight"


def drawn_network() -> EfficientNetB0:
    """Return a network with weights drawn at random after the seed is set, holding them."""
    mx.random.seed(SEED)
    network = EfficientNetB0()
    mx.eval(network.parameters())
    return network


def arrays_of(network: EfficientNetB0) -> dict[str, mx.array]:
    """Return every parameter of a network under its full name, as a file of weights has them."""
    return dict(flattened_parameters(network))


def fitting_arrays() -> dict[str, mx.array]:
    """Return the arrays of a file that fits: one for each parameter, drawn at random."""
    return arrays_of(drawn_network())


def write(path: Path, arrays: Mapping[str, mx.array]) -> Path:
    """Write arrays as a safetensors file at `path`, making its folder if need be, and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), dict(arrays))
    return path


def without(arrays: Mapping[str, mx.array], left_out: str) -> dict[str, mx.array]:
    """Return the arrays but for the one called `left_out`."""
    return {name: array for name, array in arrays.items() if name != left_out}


def with_array(
    arrays: Mapping[str, mx.array], name: str, shape: tuple[int, ...]
) -> dict[str, mx.array]:
    """Return the arrays with one of zeros of the given shape put under `name`."""
    return {**arrays, name: mx.zeros(shape)}


def apart_for_their_size(first: mx.array, second: mx.array) -> float:
    """Return the largest difference between two arrays, as a part of the largest value there."""
    assert first.shape == second.shape
    largest = mx.maximum(mx.abs(first).max(), mx.abs(second).max())
    return to_float(mx.abs(first - second).max() / largest)


def refusal(path: Path) -> str:
    """Return the message of the error that loading the file at `path` raises."""
    with pytest.raises(MissingWeightsError) as raised:
        load_network(path)
    return str(raised.value)


def points_to_download(message: str) -> bool:
    """Tell whether a message says how the files of a method are fetched, either way."""
    return "mlx-music-similarity download" in message or 'download("' in message


@pytest.fixture
def in_the_cache(temporary_cache: Path) -> Path:
    """Where the method looks for its file: under its name, in its folder of the cache.

    Nothing is made here: neither the file nor the folder.
    """
    return temporary_cache / "discogs-effnet" / "1" / FILE


@pytest.fixture
def fitting(tmp_path: Path) -> Path:
    """A file of weights that fits the network, in the temporary folder and not in the cache."""
    return write(tmp_path / "weights.safetensors", fitting_arrays())


# What the method declares.


def test_method_needs_one_file_which_is_its_weights_under_their_name() -> None:
    [asset] = DiscogsEffnet().assets

    assert asset.name == FILE


def test_weights_are_fetched_from_release_v1_of_the_repository_that_holds_them() -> None:
    [asset] = DiscogsEffnet().assets

    assert asset.url == ADDRESS


def test_hash_pinned_for_the_weights_is_64_hexadecimal_digits_that_are_not_all_zeros() -> None:
    [asset] = DiscogsEffnet().assets

    assert re.fullmatch(r"[0-9a-fA-F]{64}", asset.sha256)
    # A hash of zeros is what stands in for a hash where there is none to pin.
    assert asset.sha256 != "0" * 64


@pytest.mark.parametrize(
    "said",
    [
        "Discogs-EffNet",
        "Music Technology Group",
        "Universitat Pompeu Fabra",
        "CC BY-NC-SA 4.0",
        "non-commercial",
        "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    ],
    ids=[
        "the model",
        "whose it is",
        "where they are",
        "the licence",
        "the non-commercial term",
        "the full text",
    ],
)
def test_licence_notice_gives(said: str) -> None:
    assert said in DiscogsEffnet().licence_notice


def test_licence_notice_is_a_few_short_lines() -> None:
    lines = DiscogsEffnet().licence_notice.splitlines()

    assert 2 <= len(lines) <= 5
    assert all(0 < len(line) <= 80 for line in lines)


def test_pooling_changes_neither_the_file_nor_the_notice() -> None:
    assert DiscogsEffnet(pooling="max").assets == DiscogsEffnet().assets
    assert DiscogsEffnet(pooling="max").licence_notice == DiscogsEffnet().licence_notice


@pytest.mark.usefixtures("discogs_effnet_weights")
@pytest.mark.parametrize(
    "make",
    [
        DiscogsEffnet,
        lambda: DiscogsEffnet(pooling="max"),
        lambda: find_method("discogs-effnet"),
        lambda: find_method(DEFAULT_METHOD_NAME),
        lambda: rebuild_method("discogs-effnet", 1, {"pooling": "median"}),
    ],
    ids=["by its class", "with a setting", "by its name", "as the default", "from a record"],
)
def test_method_made_once_the_helper_pinned_other_weights_finds_them_in_place(
    make: Callable[[], Method],
) -> None:
    # The method reads the description of its file when it is made, and not before.
    assert missing_files(make()) == []


# A file that fits.


def test_weights_saved_into_the_cache_folder_load_into_a_network_that_gives_the_same_embeddings(
    in_the_cache: Path, some_patches: SomePatches
) -> None:
    network = drawn_network()
    patches = some_patches(3)
    before = network(patches)
    mx.eval(before)
    write(in_the_cache, arrays_of(network))

    loaded = load_network(in_the_cache)

    assert apart_for_their_size(loaded(patches), before) <= RELATIVE_TOLERANCE


def test_each_array_of_a_file_becomes_the_parameter_of_its_name(tmp_path: Path) -> None:
    # Array number n of the network, counted from 1, is n throughout: its weights and its
    # biases alike, which a network that was only just made has as zeros.
    shapes = {name: array.shape for name, array in fitting_arrays().items()}
    numbers = {name: float(n) for n, name in enumerate(shapes, start=1)}
    path = write(
        tmp_path / "weights.safetensors",
        {name: mx.full(shape, numbers[name]) for name, shape in shapes.items()},
    )

    loaded = load_network(path)

    furthest = mx.stack(
        [mx.abs(array - numbers[name]).max() for name, array in flattened_parameters(loaded)]
    )
    assert len(numbers) == 162
    assert to_float(furthest.max()) <= EXACT_TOLERANCE


def test_parameters_of_a_loaded_network_hold_their_values(
    fitting: Path, is_evaluated: IsEvaluated
) -> None:
    loaded = load_network(fitting)

    assert all(is_evaluated(array) for _, array in flattened_parameters(loaded))


def test_network_loaded_on_one_thread_computes_on_another(
    fitting: Path, some_patches: SomePatches, start_call: StartCall
) -> None:
    patches = some_patches(3)
    loaded = load_network(fitting)

    def compute() -> mx.array:
        results = loaded(patches)
        mx.eval(results)
        return results

    results = start_call(compute).result(TIMEOUT)

    assert isinstance(results, mx.array)
    assert apart_for_their_size(results, loaded(patches)) <= RELATIVE_TOLERANCE


def test_file_is_read_anew_at_every_call(fitting: Path) -> None:
    assert load_network(fitting) is not load_network(fitting)


# Files that do not fit.


def test_file_without_one_of_the_arrays_raises_missing_weights_error(tmp_path: Path) -> None:
    path = write(tmp_path / "weights.safetensors", without(fitting_arrays(), LEFT_OUT))

    with pytest.raises(MissingWeightsError):
        load_network(path)


# The bias of the stem has 32 values, and its weight is 32 kernels of 3 by 3 on one channel.
@pytest.mark.parametrize(
    ("name", "shape"),
    [("stem.conv.bias", (16,)), ("stem.conv.weight", (32, 1, 3, 3))],
    ids=["another number of values", "the same values laid out another way"],
)
def test_file_with_an_array_of_another_shape_raises_missing_weights_error(
    tmp_path: Path, name: str, shape: tuple[int, ...]
) -> None:
    path = write(tmp_path / "weights.safetensors", with_array(fitting_arrays(), name, shape))

    with pytest.raises(MissingWeightsError):
        load_network(path)


def test_file_with_an_array_the_network_does_not_have_raises_missing_weights_error(
    tmp_path: Path,
) -> None:
    path = write(
        tmp_path / "weights.safetensors", with_array(fitting_arrays(), TOO_MANY, (400, 1280))
    )

    with pytest.raises(MissingWeightsError):
        load_network(path)


def test_error_for_a_file_without_one_of_the_arrays_names_the_array(tmp_path: Path) -> None:
    path = write(tmp_path / "weights.safetensors", without(fitting_arrays(), LEFT_OUT))

    assert f"{LEFT_OUT!r}" in refusal(path)


def test_error_for_an_array_of_another_shape_gives_its_name_and_both_shapes(
    tmp_path: Path,
) -> None:
    path = write(
        tmp_path / "weights.safetensors",
        with_array(fitting_arrays(), "stem.conv.weight", (32, 1, 3, 3)),
    )

    message = refusal(path)

    assert "'stem.conv.weight'" in message
    assert "(32, 1, 3, 3)" in message
    assert "(32, 3, 3, 1)" in message


def test_error_for_an_array_the_network_does_not_have_names_the_array(tmp_path: Path) -> None:
    path = write(
        tmp_path / "weights.safetensors", with_array(fitting_arrays(), TOO_MANY, (400, 1280))
    )

    assert f"{TOO_MANY!r}" in refusal(path)


def test_error_for_a_file_that_does_not_fit_gives_its_path_and_does_not_point_to_download(
    tmp_path: Path,
) -> None:
    path = write(tmp_path / "weights.safetensors", without(fitting_arrays(), LEFT_OUT))

    message = refusal(path)

    assert str(path) in message
    # Fetching leaves a file alone that has the hash pinned for it, so it would not help.
    assert not points_to_download(message)


def test_error_for_a_file_with_much_wrong_names_three_things_and_counts_the_rest(
    tmp_path: Path,
) -> None:
    # The first two parameters of the network are those of the stem. All 162 are missing
    # here, and the one array that is there is not one of them, which makes 163.
    path = write(tmp_path / "weights.safetensors", {TOO_MANY: mx.zeros((400, 1280))})

    message = refusal(path)

    assert "'stem.conv.weight'" in message
    assert "'stem.conv.bias'" in message
    assert f"{LEFT_OUT!r}" not in message
    assert "160 more" in message


# Files that are no files of weights.

# What each file holds, made from the bytes of a file that fits.
NO_WEIGHTS: dict[str, Callable[[bytes], bytes]] = {
    "other bytes": lambda whole: b"these are not the bytes of a file of weights",
    "nothing": lambda whole: b"",
    "a file of weights cut short": lambda whole: whole[: len(whole) // 2],
}


@pytest.fixture(params=NO_WEIGHTS.values(), ids=list(NO_WEIGHTS))
def no_weights(request: pytest.FixtureRequest, fitting: Path) -> Path:
    """A file that cannot be read as a file of weights, for each of the kinds above."""
    cut: Callable[[bytes], bytes] = request.param
    fitting.write_bytes(cut(fitting.read_bytes()))
    return fitting


def test_file_that_is_no_safetensors_file_raises_missing_weights_error(no_weights: Path) -> None:
    with pytest.raises(MissingWeightsError):
        load_network(no_weights)


def test_error_for_a_file_that_is_no_safetensors_file_gives_its_path_and_does_not_point_to_download(
    no_weights: Path,
) -> None:
    message = refusal(no_weights)

    assert str(no_weights) in message
    assert not points_to_download(message)


def test_path_with_nothing_at_it_raises_file_not_found_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_network(tmp_path / "weights.safetensors")


def test_path_of_a_folder_raises_is_a_directory_error(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_network(tmp_path)


def test_file_that_may_not_be_read_raises_permission_error(
    fitting: Path, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()

    with pytest.raises(PermissionError):
        load_network(fitting)


# The one network that is kept.


def test_second_call_for_a_path_gives_the_network_of_the_first(fitting: Path) -> None:
    first = kept_network(fitting)

    # The path is made again, so that it is an equal one and not the same object.
    assert kept_network(Path(str(fitting))) is first


def test_another_path_gives_another_network(tmp_path: Path) -> None:
    first = write(tmp_path / "first" / "weights.safetensors", fitting_arrays())
    second = write(tmp_path / "second" / "weights.safetensors", fitting_arrays())

    assert kept_network(first) is not kept_network(second)


def test_network_of_the_path_before_is_let_go_when_another_path_is_asked_for(
    tmp_path: Path,
) -> None:
    first = write(tmp_path / "first" / "weights.safetensors", fitting_arrays())
    second = write(tmp_path / "second" / "weights.safetensors", fitting_arrays())
    kept = weakref.ref(kept_network(first))

    kept_network(second)

    gc.collect()
    assert kept() is None


def test_path_that_could_not_be_loaded_is_tried_again_at_the_next_call(tmp_path: Path) -> None:
    path = tmp_path / "weights.safetensors"
    with pytest.raises(FileNotFoundError):
        kept_network(path)
    write(path, fitting_arrays())

    assert isinstance(kept_network(path), EfficientNetB0)


# The method by itself.


@pytest.mark.usefixtures("discogs_effnet_weights")
def test_method_is_given_the_same_network_at_every_call() -> None:
    # The method asks for its network with nothing of its own, so there is one for every
    # method object, whatever its setting.
    assert _network() is _network()


def test_error_for_weights_that_are_not_there_gives_their_path_and_how_to_fetch_them(
    in_the_cache: Path, some_patches: SomePatches
) -> None:
    with pytest.raises(MissingWeightsError) as raised:
        DiscogsEffnet().compute(some_patches(1))

    message = str(raised.value)
    assert str(in_the_cache) in message
    assert "mlx-music-similarity download discogs-effnet" in message
    assert 'download("discogs-effnet")' in message


@pytest.mark.usefixtures("discogs_effnet_weights")
def test_compute_raises_missing_weights_error_when_the_file_may_not_be_read(
    some_patches: SomePatches, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()

    with pytest.raises(MissingWeightsError):
        DiscogsEffnet().compute(some_patches(1))


def test_compute_with_a_file_that_does_not_fit_raises_an_error_that_does_not_point_to_download(
    in_the_cache: Path, some_patches: SomePatches
) -> None:
    write(in_the_cache, without(fitting_arrays(), LEFT_OUT))

    with pytest.raises(MissingWeightsError) as raised:
        DiscogsEffnet().compute(some_patches(1))

    assert f"{LEFT_OUT!r}" in str(raised.value)
    assert not points_to_download(str(raised.value))


def test_compute_works_once_the_file_is_in_place_after_a_call_that_found_none(
    in_the_cache: Path, some_patches: SomePatches
) -> None:
    method = DiscogsEffnet()
    patches = some_patches(1)
    with pytest.raises(MissingWeightsError):
        method.compute(patches)
    # Loading does not look at the hash, so a file that fits is enough here.
    write(in_the_cache, fitting_arrays())

    assert method.compute(patches).shape == (1, 1280)


def test_compute_given_a_folder_uses_the_file_there_and_not_the_one_in_the_cache(
    discogs_effnet_weights: EfficientNetB0, tmp_path: Path, some_patches: SomePatches
) -> None:
    mx.random.seed(SEED + 1)
    other = EfficientNetB0()
    write(tmp_path / "elsewhere" / FILE, arrays_of(other))
    patches = some_patches(2)

    results = DiscogsEffnet().compute(patches, tmp_path / "elsewhere")

    assert apart_for_their_size(results, other(patches)) <= RELATIVE_TOLERANCE


# The method in a library.


def noise() -> list[float]:
    """Return two and a half seconds of noise, the same at every call.

    That is 40,000 samples drawn evenly from between -0.5 and 0.5 after the seed is set,
    which is enough for one patch and far from silent.
    """
    mx.random.seed(SEED)
    return to_list(mx.random.uniform(low=-0.5, high=0.5, shape=(40_000,)), float)


@pytest.fixture
def decoded(decode_as: DecodeAs) -> list[Path]:
    """Have a library decode its track to the noise above, and say when it does.

    The stand-in that all the tests share is put where the library has its tracks decoded,
    so an analysis starts no program. It gives the file of the one track here, `track.flac`,
    its samples.

    The value is a list that the path of a track is added to each time it is decoded.
    """
    return decode_as({"track.flac": noise()})


@pytest.fixture
def library(tmp_path: Path) -> Library:
    """A library with one pending track, "track", whose file is in the temporary folder."""
    file = tmp_path / "track.flac"
    file.touch()
    library = Library()
    library.add_track(file, key="track")
    return library


@pytest.mark.usefixtures("discogs_effnet_weights")
@pytest.mark.parametrize(
    "named",
    [lambda: None, lambda: "discogs-effnet", lambda: DiscogsEffnet(pooling="max")],
    ids=["as the default", "by its name", "made by its class"],
)
def test_library_analyses_a_track_with_the_weights_that_the_helper_put_in_the_cache(
    library: Library, decoded: list[Path], named: Callable[[], Method | str | None]
) -> None:
    report = library.analyze(method=named())

    assert report.analyzed == ["track"]
    assert report.failed == {}
    assert len(decoded) == 1


def test_analysis_without_the_file_raises_missing_weights_error_before_anything_is_decoded(
    library: Library, decoded: list[Path]
) -> None:
    with pytest.raises(MissingWeightsError):
        library.analyze()

    assert decoded == []


def test_error_of_an_analysis_without_the_file_gives_its_path_and_how_to_fetch_it(
    library: Library, decoded: list[Path], in_the_cache: Path
) -> None:
    with pytest.raises(MissingWeightsError) as raised:
        library.analyze()

    message = str(raised.value)
    assert str(in_the_cache) in message
    assert "mlx-music-similarity download discogs-effnet" in message


def test_analysis_with_a_file_that_fits_but_has_another_hash_raises_before_anything_is_decoded(
    library: Library, decoded: list[Path], in_the_cache: Path
) -> None:
    # The file fits the network, and the method could load it. But its weights were drawn
    # here, so it has not the hash that is pinned, and the check that an analysis makes first
    # turns it away.
    write(in_the_cache, fitting_arrays())

    with pytest.raises(MissingWeightsError):
        library.analyze()

    assert decoded == []


class CacheMovingDecoder:
    """A decoder that points the cache at another folder before it decodes, then decodes.

    It stands for a run during which the folder the cache variable names changes, as it does
    when the variable is changed, or when it is relative and the working folder changes. The
    decoding is that of the stand-in it was given.
    """

    def __init__(self, decoder: Decoder, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._decoder = decoder
        self._folder = folder
        self._monkeypatch = monkeypatch

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Point the cache variable at the other folder, then decode as the stand-in does."""
        self._monkeypatch.setenv("MLX_MUSIC_SIMILARITY_CACHE", str(self._folder))
        return self._decoder(path, spec)

    def stop(self) -> None:
        """Tell the stand-in to stop."""
        self._decoder.stop()


def test_analysis_computes_with_the_weights_it_checked_when_the_cache_moves_during_the_run(
    library: Library,
    decoded: list[Path],
    discogs_effnet_weights: EfficientNetB0,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Another file of weights, which fits the network as well, in a folder laid out as the
    # cache is. The cache is pointed there once the files were checked, before any batch.
    other = tmp_path / "other cache"
    mx.random.seed(SEED + 1)
    write(other / "discogs-effnet" / "1" / FILE, arrays_of(EfficientNetB0()))
    # The stand-in that `decoded` put in place, which decodes the noise.
    assert _library._decoder is not None
    monkeypatch.setattr(
        _library, "_decoder", CacheMovingDecoder(_library._decoder, other, monkeypatch)
    )
    method = DiscogsEffnet()
    samples = mx.array(noise())
    expected = method.combine(discogs_effnet_weights(method.prepare(samples)))

    library.analyze()

    row = library._tracks.by_key("track").row
    assert library._store is not None and row is not None
    assert apart_for_their_size(library._store.vector(row), expected) <= RELATIVE_TOLERANCE
