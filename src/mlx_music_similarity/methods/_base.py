"""What every analysis method is to the code that runs it, and how one is found by name."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import mlx.core as mx

from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.audio._spec import AudioSpec


@dataclass(frozen=True, kw_only=True)
class Method(ABC):
    """A named way of turning a track into a vector, with its settings.

    A method is written as a frozen dataclass that inherits from this one. Each field it
    adds is one of its settings. That gives every method the same behaviour:

    - It cannot be changed once it is made, and making it only stores what it was given.
    - Two methods of one class are equal when their name, version and every setting are
      equal, and equal methods have the same hash.

    A method has two sides, kept apart here. What it declares tells the code that runs it
    how to feed it, `audio` and `batch_size`, and what has to be on the machine for it,
    `assets` and `licence_notice`. None of them is a setting, and none takes part in
    equality or in the hash: two methods with one name, one version and the same settings
    give the same vectors. What it does is the three jobs, `prepare`, `compute` and
    `combine`. A track's vector comes from preparing its samples, computing its items in
    batches of any size, alongside the items of any other tracks, and combining its results.

    `compute` and `combine` work nothing out by themselves. Each returns an array that MLX
    has not evaluated yet and decides nothing from the values of an array, so that the
    caller chooses where the work is done.

    `prepare` is held to the same, with one exception, which is for a method that can only
    tell from the values of the samples whether a track can be analysed. Such a `prepare`
    may have MLX work out the items it returns together with what it decides from, in a
    single evaluation at most, on the thread it is called on. The one thing it may decide
    from values is to turn the track away by raising `AnalysisError`.

    Attributes:
        name: The name of the method, the same for every version and setting of it.
        version: A counter that goes up when the method starts giving other vectors for the
            same audio.
        audio: The form the method needs a track's audio in.
        batch_size: How many items to hand to `compute` at once, unless told otherwise.
        assets: The files that have to be on the machine before the method can compute. A
            method that works without any has none.
        licence_notice: What a user is told before those files are fetched: whose they are
            and on what terms they may be used. It is empty when there is nothing to tell.
    """

    name: str
    version: int
    audio: AudioSpec = field(compare=False)
    batch_size: int = field(compare=False)
    assets: tuple[Asset, ...] = field(default=(), compare=False)
    licence_notice: str = field(default="", compare=False)

    @property
    def settings(self) -> Mapping[str, object]:
        """The value of each setting under its name."""
        return {
            setting.name: getattr(self, setting.name)
            for setting in fields(self)
            if setting.name not in _NOT_SETTINGS
        }

    @abstractmethod
    def prepare(self, samples: mx.array) -> mx.array:
        """Turn the audio of one track into items that all have one shape.

        Args:
            samples: The samples of one whole track, in the form `audio` describes.

        Returns:
            The items of the track, one after another along the first axis.
        """

    @abstractmethod
    def compute(self, items: mx.array, files: Path | None = None) -> mx.array:
        """Work out the result for each item of a batch.

        The result for an item must not depend on the other items of the batch, which may
        come from any number of tracks.

        Args:
            items: Items made by `prepare`, one after another along the first axis.
            files: The folder that holds the files of the method, as the caller checked
                it. When it is None, the method finds the folder itself, at the call. A
                method that needs no files does not look at it.

        Returns:
            One result for each item, in the order of the items, along the first axis.
        """

    @abstractmethod
    def combine(self, results: mx.array) -> mx.array:
        """Turn the results for one track into the vector of the track.

        Args:
            results: The result for every item of the track, in the order of its items,
                along the first axis.

        Returns:
            The vector, which has one axis.
        """


# The fields every method has. Whatever else a method holds is a setting.
_NOT_SETTINGS = frozenset(declared.name for declared in fields(Method))

# The name of the method to use when neither the caller nor the library says which.
DEFAULT_METHOD_NAME = "discogs-effnet"

# Under each known name, what makes that method with the settings it has when none are given.
_makers: dict[str, Callable[[], Method]] = {}


def register_method(name: str, make: Callable[[], Method]) -> None:
    """Make a method known by name, for as long as the process runs.

    Args:
        name: The name to find the method by.
        make: What returns the method when called with no arguments, so that every setting
            has its default value.
    """
    _makers[name] = make


def find_method(method: Method | str) -> Method:
    """Return the method that a caller means by a method or by the name of one.

    Args:
        method: A method, which is returned as it is, or the name of a registered method,
            which stands for that method with its default settings.

    Returns:
        The method.

    Raises:
        TypeError: If `method` is neither a method nor a string.
        ValueError: If `method` is a string that no method is registered under.
    """
    if isinstance(method, Method):
        return method
    if not isinstance(method, str):
        raise TypeError(f"method must be a method or the name of one, not {type(method).__name__}")
    if method not in _makers:
        raise ValueError(
            f"no analysis method is called {method!r}; the known names are {sorted(_makers)}"
        )
    return _makers[method]()


def rebuild_method(name: str, version: int, settings: Mapping[str, object]) -> Method:
    """Return the method that was recorded as a name, a version and settings.

    It is made from the method registered under the name, so it is of that class and is fed
    as that one is. A setting that is not given keeps the default value. The version need
    not be the registered one: a method recorded at another version comes back at that
    version, equal to no method this package makes by itself.

    Args:
        name: The name the method is registered under.
        version: The version to give the method.
        settings: The value of each setting to give the method, under its name.

    Returns:
        The method.

    Raises:
        ValueError: If no method is registered under `name`, or if `settings` names
            something that is not a setting of the method.
        Exception: Whatever the method raises when it is made with a setting it does not
            accept.
    """
    rebuilt = _with_settings(find_method(name), settings)
    if version != rebuilt.version:
        # The one place where a method is given a version: a method cannot be changed
        # through its attributes, and its class need not take a version when it is made, so
        # the value is put straight onto the object, which was made for this call alone.
        object.__setattr__(rebuilt, "version", version)
    return rebuilt


def current_version_of(method: Method) -> Method:
    """Return a method as this package has it: with the same name and settings, up to date.

    Args:
        method: Any method.

    Returns:
        `method` itself if it is at the version registered under its name, or if nothing is
        registered under its name, since no other version of it is known then. Otherwise
        the method registered under its name, with the settings of `method`.

    Raises:
        ValueError: If `method` has a setting that the method registered under its name
            does not have.
        Exception: Whatever the registered method raises when it is made with a setting it
            does not accept.
    """
    if method.name not in _makers:
        return method
    current = find_method(method.name)
    if current.version == method.version:
        return method
    return _with_settings(current, method.settings)


def _with_settings(method: Method, settings: Mapping[str, Any]) -> Method:
    """Return a new method like `method` except for the settings given.

    The values are typed loosely because which settings there are, and of what types, is
    known to the class of the method and not here.

    Raises:
        ValueError: If `settings` names something that is not a setting of `method`.
    """
    unknown = sorted(set(settings) - set(method.settings))
    if unknown:
        raise ValueError(
            f"the method {method.name!r} has no setting called {', '.join(map(repr, unknown))}; "
            f"its settings are {sorted(method.settings)}"
        )
    # Made by the class of the method from its settings, so that the class checks them as
    # it does for any caller. What the class does not take as an argument keeps its value.
    return replace(method, **settings)
