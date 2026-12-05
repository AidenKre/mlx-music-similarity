# Contributing

Thanks for your interest in the project. This page says what a change needs before it can be merged. How you get there is up to you.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and needs an Apple Silicon Mac, because it is built on [MLX](https://github.com/ml-explore/mlx).

```
uv sync
```

## Checks

Every commit should pass all four:

```
uv run pytest          # tests
uv run ruff format     # formatting
uv run ruff check      # linting
uv run mypy            # type checking
```

## What a change must include

- **Tests.** New behaviour comes with tests that cover it. A bug fix comes with a test that fails without the fix.
- **Passing checks.** All four checks above pass.
- **Type hints** on every function, and a docstring on every public name.
- **No new dependencies** without discussing it first. The package has two:
  - MLX, its only Python dependency. In particular it does not use NumPy.
  - The `ffmpeg` program, which must be installed to analyse audio. It is not needed to run the tests.
- **No binary files.** Do not add audio, model weights, or other binary files to the repository.

## Tests

The test suite is unit tests only.

- **Deterministic.** A test gives the same result on every run and every machine. Use fixed seeds. Do not depend on the clock, on timing, or on the order tests run in.
- **Self-contained.** A test must not need anything outside the repository and its Python dependencies: no external programs such as ffmpeg, no network, no downloaded model weights, no audio files. Where the code talks to one of these, the test replaces it with a stand-in.
- **Fast.** The whole suite should run in seconds.
- **One behaviour per test,** with a name that says what the behaviour is.
- **Explicit tolerances.** Compare floating-point results with a stated tolerance, never with `==`.

## Code

- **Public and internal.** The public API is what the package documents for its users, starting from the names at the top of the package, which `tests/test_public_api.py` pins. Everything else is internal and may change, whatever its name; a file or name that starts with an underscore is always internal. Changing the public API needs discussion first; please open an issue.
- **Imports go one way.** Within the package, code imports only from the parts it is built on, never from the parts built on it. So a building block knows nothing about what uses it, and there are no import cycles. `tests/test_import_rules.py` holds the table of which part may use which and checks every file against it. A new dependency between parts means changing that table, which needs discussion first.
- **MLX evaluates lazily.** Force a value only where one is needed. Avoid `.item()`, `.tolist()` and Python conditions on arrays inside loops over tracks or patches, since each one waits for the device.
- **Speed claims need measurements.** A change described as faster comes with measurements: repeated runs, with statistics, that someone else can repeat. Where the benchmark in this repository measures what the change affects, the measurements come from it.

## Commits

- **[Conventional Commits](https://www.conventionalcommits.org/)** for messages: `feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`, `perf:`. The subject line says what changed; the body says why, when that is not obvious.
- **Small and single-purpose.** One commit does one thing.
- **Refactors are separate.** A refactoring commit changes no behaviour, and a behaviour change does not hide a refactor.
- **Every commit passes the checks,** so the history can be searched for the commit that introduced a problem.

## Pull requests

- One topic per pull request.
- Say what the change does and why.

## Licensing

- Code contributions are accepted under the project's MIT licence.
- Model weights are published separately under their own licence, which is why they are kept out of this repository.
