# Repository instructions

BioPsyKit is a Python package for the analysis of biopsychological data (ECG, ICG, EEG, IMU, sleep, saliva,
questionnaires, protocols, statistics). Source code lives in `src/biopsykit`, tests in `tests`, example notebooks in
`examples`, and the Sphinx docs in `docs`.

## Environment

- Use the existing project environment in `.venv` (Python version pinned in `.python-version`, all extras and the
  `dev` group installed). Do not create new virtual environments, conda environments, or tox/nox environments, and do
  not use `pip install`.
- Run every tool through uv without syncing: `uv run --no-sync <command>`.
- Never run a plain `uv sync`: it removes the extras (e.g., `mne`) from the environment. If dependencies really have
  to change, ask first, then edit `pyproject.toml` (or use `uv add`) and run
  `uv sync --all-extras --group dev` so the lock file and environment stay consistent.
- Do not run `uv lock --upgrade` or bump dependency bounds unless the task asks for it.

### Git worktrees

A git worktree has no `.venv` of its own. Do not let uv create one there. Use the main checkout's environment and put
the worktree's sources first on the import path, otherwise the editable install imports the main checkout's code:

```bash
PYTHONPATH="$PWD/src" /Users/richer/Documents/PhD/Code_Repositories/BioPsyKit/BioPsyKit/.venv/bin/python -m pytest tests/<path>
```

## Commands

- Targeted tests first: `uv run --no-sync pytest tests/<file_or_folder>`
- Full test suite with coverage: `uv run --no-sync poe test`
- Format and apply safe lint fixes: `uv run --no-sync poe format`
- Lint: `uv run --no-sync poe lint`
- Same checks as CI: `uv run --no-sync poe ci_check`
- Docs: `uv run --no-sync poe docs` (needs `pandoc`)

Before finishing a task, run the relevant tests and `poe ci_check`, and report what you ran and the result.

## Code style

- Format and lint with ruff (`.ruff.toml`): line length 120, target Python 3.10. Do not add black, isort, flake8, or
  other formatters/linters.
- NumPy-style docstrings for all public functions, classes, and methods (enforced by ruff's `D` rules).
- Use type hints for public APIs. Keep the existing module structure: private implementation modules are
  underscore-prefixed (`_module.py`) and the public API is exported from the package `__init__.py`.
- Signal processing algorithms are tpcp algorithms derived from the base classes in `biopsykit.signals`
  (`_base.py`, `_base_extraction.py` and the modality-specific `_base*.py`). Actions return `self`, store results in
  attributes with a trailing underscore, and must not modify constructor parameters.
- Do not change numerical behavior of published algorithms without being asked. If a change alters results, say so
  explicitly and add or update a test that pins the expected values.
- Prefer pandas/NumPy vectorized code; use label-based indexing (`.loc`) instead of positional assumptions on
  DataFrame indices.

## Tests and data

- Add or update tests in `tests` for every behavior change; algorithm tests go in `tests/test_algorithms`.
- Use the existing test data in `tests/test_data` and the `biopsykit.example_data` helpers. Do not download data or
  pretrained models in tests unless the test already does so.

## Changes and documentation

- Record user-facing changes in `CHANGELOG.md` under the upcoming version, using the existing format
  (`### New Features`, `### Changes`, `### Bugfixes`, `### Internal Changes`, each entry prefixed with the module, e.g.
  `` `biopsykit.signals.icg`: ``).
- Keep `README.md` and `CONTRIBUTING.md` in line with the uv-based workflow.
- Do not commit, push, or create branches unless asked. Never commit generated files (`docs/_build`, `coverage.xml`,
  `.coverage`, `dist`).
