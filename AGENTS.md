# Instructions for coding agents

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Everything there applies to you. This file adds how to work.

## Workflow

Work test-first, one small step at a time:

1. **Red.** Write the test for the next piece of behaviour. Run it and confirm it fails for the expected reason.
2. **Green.** Write the least code that makes it pass. Run the whole suite.
3. **Refactor.** Look for a simplification, in the new code and in what it touches. Make it only if the tests stay green. If there is nothing to improve, move on.

Commit the test together with the code that makes it pass. A refactor gets its own commit.

## Before every commit

Run all four checks and fix what they report:

```
uv run pytest
uv run ruff format
uv run ruff check
uv run mypy
```

## Branches

- Never commit to `main`.
- Each phase of work is one branch and one pull request, so it can be reviewed as a unit.
- Do not push, open a pull request, or merge unless asked to.

## Ask first

- Before adding a dependency.
- Before changing the public API.
- Before changing these instructions or CONTRIBUTING.md.

## Reporting

- When a test cannot be made to pass, say so and show the output. Do not weaken the test to get a green run.
- State what was verified and what was not.
