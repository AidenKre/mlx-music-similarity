"""Where the files that methods depend on are kept on this machine.

Every test says which platform, which environment variables and which home folder the
answer is worked out from, so none depends on the machine it runs on. Working out a folder
creates nothing, so the home folder named here does not have to exist.
"""

from pathlib import Path

import pytest

from mlx_music_similarity.assets._cache import cache_folder, method_folder

HOME = Path("/home/someone")

# The variable that names the cache folder outright.
OVERRIDE = "MLX_MUSIC_SIMILARITY_CACHE"


def test_macos_keeps_the_cache_in_the_library_caches_of_the_home_folder() -> None:
    folder = cache_folder(platform="darwin", environ={}, home=HOME)

    assert folder == HOME / "Library" / "Caches" / "mlx-music-similarity"


def test_macos_does_not_look_at_xdg_cache_home() -> None:
    folder = cache_folder(platform="darwin", environ={"XDG_CACHE_HOME": "/xdg"}, home=HOME)

    assert folder == HOME / "Library" / "Caches" / "mlx-music-similarity"


def test_another_platform_keeps_the_cache_under_xdg_cache_home() -> None:
    folder = cache_folder(platform="linux", environ={"XDG_CACHE_HOME": "/xdg"}, home=HOME)

    assert folder == Path("/xdg/mlx-music-similarity")


def test_another_platform_uses_dot_cache_in_the_home_folder_without_xdg_cache_home() -> None:
    folder = cache_folder(platform="linux", environ={}, home=HOME)

    assert folder == HOME / ".cache" / "mlx-music-similarity"


def test_empty_xdg_cache_home_counts_as_unset() -> None:
    folder = cache_folder(platform="linux", environ={"XDG_CACHE_HOME": ""}, home=HOME)

    assert folder == HOME / ".cache" / "mlx-music-similarity"


def test_relative_xdg_cache_home_is_ignored() -> None:
    folder = cache_folder(platform="linux", environ={"XDG_CACHE_HOME": "caches"}, home=HOME)

    assert folder == HOME / ".cache" / "mlx-music-similarity"


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_override_wins_on_every_platform(platform: str) -> None:
    environ = {OVERRIDE: "/elsewhere/kept", "XDG_CACHE_HOME": "/xdg"}

    folder = cache_folder(platform=platform, environ=environ, home=HOME)

    assert folder == Path("/elsewhere/kept")


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        ("darwin", HOME / "Library" / "Caches" / "mlx-music-similarity"),
        ("linux", HOME / ".cache" / "mlx-music-similarity"),
    ],
)
def test_empty_override_counts_as_unset(platform: str, expected: Path) -> None:
    folder = cache_folder(platform=platform, environ={OVERRIDE: ""}, home=HOME)

    assert folder == expected


def test_relative_override_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    folder = cache_folder(platform="darwin", environ={OVERRIDE: "kept"}, home=HOME)

    assert folder == tmp_path.resolve() / "kept"


def test_home_folder_shorthand_in_the_override_is_not_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    folder = cache_folder(platform="darwin", environ={OVERRIDE: "~/kept"}, home=HOME)

    assert folder == tmp_path.resolve() / "~" / "kept"


def test_files_of_a_method_live_under_its_name_and_its_version() -> None:
    folder = method_folder("fake", 2, platform="darwin", environ={}, home=HOME)

    assert folder == HOME / "Library" / "Caches" / "mlx-music-similarity" / "fake" / "2"


def test_override_takes_the_place_of_the_cache_folder_and_not_of_the_folder_of_a_method() -> None:
    environ = {OVERRIDE: "/elsewhere/kept"}

    folder = method_folder("fake", 2, platform="darwin", environ=environ, home=HOME)

    assert folder == Path("/elsewhere/kept/fake/2")


def test_working_out_a_folder_creates_nothing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    xdg = {"XDG_CACHE_HOME": str(tmp_path / "xdg")}
    override = {OVERRIDE: str(tmp_path / "kept")}

    method_folder("fake", 2, platform="darwin", environ={}, home=home)
    method_folder("fake", 2, platform="linux", environ={}, home=home)
    method_folder("fake", 2, platform="linux", environ=xdg, home=home)
    method_folder("fake", 2, platform="linux", environ=override, home=home)

    assert list(tmp_path.iterdir()) == [home]
    assert list(home.iterdir()) == []


def test_environment_of_the_process_is_read_when_none_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OVERRIDE, "/elsewhere/kept")

    assert cache_folder() == Path("/elsewhere/kept")


def test_home_folder_of_the_user_is_asked_for_when_none_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    folder = cache_folder(platform="darwin", environ={})

    assert folder == tmp_path / "Library" / "Caches" / "mlx-music-similarity"
