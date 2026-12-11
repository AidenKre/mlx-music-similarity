"""The keys and paths that are accepted, and the form they are given."""

import errno
from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity.library._helpers import default_key, normalise_path, validate_key


class Location:
    """A path-like object that is not a `Path`."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __fspath__(self) -> str:
        return self._text


def test_str_key_is_accepted() -> None:
    validate_key("song")


def test_int_key_is_accepted() -> None:
    validate_key(7)


@pytest.mark.parametrize("key", [True, False])
def test_bool_key_is_rejected(key: bool) -> None:
    with pytest.raises(TypeError):
        validate_key(key)


def test_float_key_is_rejected() -> None:
    with pytest.raises(TypeError):
        validate_key(1.5)


def test_none_key_is_rejected() -> None:
    with pytest.raises(TypeError):
        validate_key(None)


@pytest.mark.parametrize("key", [b"song", ("song",), Path("song")], ids=["bytes", "tuple", "Path"])
def test_key_of_another_type_is_rejected(key: object) -> None:
    with pytest.raises(TypeError):
        validate_key(key)


def test_str_path_is_accepted(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(str(resolved / "a.mp3")) == resolved / "a.mp3"


def test_path_object_is_accepted(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(resolved / "a.mp3") == resolved / "a.mp3"


def test_other_path_like_object_is_accepted(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(Location(str(resolved / "a.mp3"))) == resolved / "a.mp3"


@pytest.mark.parametrize(
    "path", [7, 1.5, None, b"a.mp3", ["a.mp3"]], ids=["int", "float", "None", "bytes", "list"]
)
def test_path_of_another_type_is_rejected(path: Any) -> None:
    with pytest.raises(TypeError):
        normalise_path(path)


class BytesLocation:
    """A path-like object that gives its path as bytes."""

    def __fspath__(self) -> bytes:
        return b"a.mp3"


def test_path_like_object_that_gives_bytes_is_rejected() -> None:
    path: Any = BytesLocation()
    with pytest.raises(TypeError, match="must give its path as a str"):
        normalise_path(path)


def test_relative_path_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("a.mp3") == tmp_path.resolve() / "a.mp3"


def test_home_folder_shorthand_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert normalise_path("~/a.mp3") == tmp_path.resolve() / "a.mp3"


def test_name_that_starts_with_a_tilde_and_names_no_user_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("~b.mp3") == tmp_path.resolve() / "~b.mp3"


# pathlib drops a leading `./` before it looks for the tilde, and so does the library.
@pytest.mark.parametrize("path", ["./~/a.mp3", Path("./~/a.mp3")], ids=["str", "Path"])
def test_home_folder_shorthand_after_a_leading_dot_step_is_expanded(
    path: str | Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert normalise_path(path) == tmp_path.resolve() / "home" / "a.mp3"


def test_name_that_starts_with_a_tilde_after_a_leading_dot_step_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("./~b.mp3") == tmp_path.resolve() / "~b.mp3"


def test_parent_folder_step_is_removed(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(resolved / "albums" / ".." / "a.mp3") == resolved / "a.mp3"


def test_symlink_is_resolved(tmp_path: Path) -> None:
    target = tmp_path.resolve() / "a.mp3"
    target.touch()
    link = tmp_path / "link.mp3"
    link.symlink_to(target)
    assert normalise_path(link) == target


# Which paths `Path.resolve` refuses, and how, differs between Python versions, so a
# stand-in refuses here. The tests of the library methods use real paths.
@pytest.mark.parametrize(
    ("refusal", "code"),
    [
        (RuntimeError("Symlink loop from 'a.mp3'"), errno.ELOOP),
        (ValueError("lstat: embedded null character in path"), errno.EINVAL),
    ],
    ids=["symlink loop", "null character"],
)
def test_path_that_cannot_be_resolved_raises_os_error(
    refusal: Exception, code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, strict: bool = False) -> Path:
        raise refusal

    monkeypatch.setattr(Path, "resolve", refuse)
    with pytest.raises(OSError) as raised:
        normalise_path("a.mp3")
    assert (raised.value.errno, raised.value.filename) == (code, "a.mp3")


@pytest.mark.parametrize("path", ["a.mp3", "~/a.mp3", "albums/../a.mp3"])
def test_default_key_is_the_path_text_as_passed(path: str) -> None:
    assert default_key(path) == path


def test_default_key_of_a_path_object_is_its_text() -> None:
    assert default_key(Path("albums/../a.mp3")) == "albums/../a.mp3"
