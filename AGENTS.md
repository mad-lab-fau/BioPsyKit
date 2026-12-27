# Repository instructions

BioPsyKit is a Python package for the analysis of biopsychological data (ECG, ICG, EEG, IMU, sleep, saliva,
questionnaires, protocols, statistics). Source code lives in `src/biopsykit`, tests in `tests`, example notebooks in
`examples`, and the Sphinx docs in `docs`.

## Environment

- Use the existing project environment in `.venv` (Python version pinned in `.python-version`). It is synced with
  `uv sync --all-extras --all-groups`, which installs all extras (e.g., `mne`) and the `dev`, `test`, `docs`, and
  `notebooks` groups. Do not create new virtual environments, conda environments, or tox/nox environments, and do not
  use `pip install`. Exception: create a separate env only if the user explicitly approves it, and only inside a
  worktree (e.g., to test another Python version or a dependency change). Delete it afterwards and never commit it.
  If the user approved testing other Python or dependency versions, prefer an ephemeral uv environment:
  `uv run --isolated --python 3.13 --extra mne --group test --with "mne==1.10.0" python -m pytest tests/<path>`
  (add `--resolution lowest-direct` for the lowest allowed versions). It creates no `.venv` in the worktree and does
  not touch the shared `.venv`.
- Run every tool through uv without syncing: `uv run --no-sync <command>`. Worktrees are the exception (see below).
- Never run a plain `uv sync` or `uv sync --group dev` alone: they remove extras and the docs/notebook tooling from the
  environment. If dependencies really have to change, ask first, then edit `pyproject.toml` (or use `uv add`), run
  `uv lock`, and sync the main checkout with `uv sync --all-extras --all-groups`. Never sync the shared venv from a
  worktree. Verify the lock with `uv lock --check` (add `--no-config` if a user-level uv config interferes).
- Do not run `uv lock --upgrade` or bump dependency bounds unless the task asks for it.
- Dependency groups: `dev` (includes `test`, plus Ruff and Poe), `test`, `docs` (Sphinx toolchain and `ipykernel`), and
  `notebooks` (kernel dependencies only: `ipykernel`, `ipympl`; JupyterLab is not included).
- Supported Python versions: `requires-python >=3.10`. CI tests 3.10, 3.11, 3.12, and 3.13.

### Git worktrees

A git worktree has no `.venv` of its own. Do not let uv create one there (unless the user approved a temporary env).
Instead of `uv run --no-sync`, use the main checkout's environment and put the worktree's sources first on the import
path, otherwise the editable install imports the main checkout's code:

```bash
MAIN=/Users/richer/Documents/PhD/Code_Repositories/BioPsyKit/BioPsyKit
PYTHONPATH="$PWD/src" $MAIN/.venv/bin/python -m pytest tests/<path>
```

`poe` tasks run in the active environment (simple executor), so they work the same way. Put the main venv first on
`PATH`, otherwise a different `ruff` or `pytest` may be picked up:

```bash
PATH=$MAIN/.venv/bin:$PATH PYTHONPATH="$PWD/src" poe ci_check
```

To execute notebooks from a worktree (e.g.,
`$MAIN/.venv/bin/jupyter nbconvert --to notebook --execute --output-dir "$(mktemp -d)" <notebook>`), export
`PYTHONPATH="$PWD/src"` in the same shell; otherwise the kernel imports the main checkout's sources. Never commit
executed notebook outputs.

Explicit uv commands can still create a `.venv` in a worktree. Use `UV_NO_SYNC=1` for version bumps (`poe version`
calls `uv version`) and `uv add --no-sync` (or edit `pyproject.toml` and run `uv lock`) for dependency changes.

## Commands

- Targeted tests first: `uv run --no-sync pytest tests/<file_or_folder>`
- Full test suite with coverage: `uv run --no-sync poe test`
- Format and apply safe lint fixes: `uv run --no-sync poe format`
  This command can reformat unrelated files across the repository. Check `git status --short` and `git diff`
  afterwards. Keep unrelated changes out of commits and preserve existing work.
- Lint: `uv run --no-sync poe lint`
- Same checks as CI: `uv run --no-sync poe ci_check`
  `lint` and `ci_check` run `ruff check` on `src` only, so lint rules (e.g., docstring rules) are not enforced on
  `tests`. `ci_check` also runs `ruff format --check` on the whole repository, including `tests`.
- Docs: `uv run --no-sync poe docs` (needs `pandoc`). `docs/conf.py` rewrites `%matplotlib widget` to `inline` for
  the docs build, so the docs do not need `ipympl`.

Before finishing a task, run the relevant tests and `poe ci_check`, and report what you ran and the result.
For purely prose Markdown changes (e.g., `CHANGELOG.md`, `AGENTS.md`, `CONTRIBUTING.md`), local
pytest and `poe ci_check` runs may be skipped. Review the content, run `git diff --check`, and report the reason
for skipping the checks. Previously successful tests remain applicable after subsequent prose-only Markdown
changes if the tested code and base are unchanged. Changes to executable documentation, tests, code,
configuration, dependencies, relevant data, or other inputs to Python tests or package builds (e.g., `README.md`)
still require the appropriate tests and `poe ci_check`. Validate the documentation build as appropriate when its
inputs change. Pure prose copied into the Sphinx documentation remains eligible for the Python-check exception.

## Code style

- Format and lint with ruff (`.ruff.toml`): line length 120, target Python 3.10. Do not add black, isort, flake8, or
  other formatters/linters.
- NumPy-style docstrings for all public functions, classes, and methods (enforced by ruff's `D` rules).
- Do not use RST tables in docstrings; the Sphinx build with `pydata_sphinx_theme` crashes on them. Use lists instead.
- Use type hints for public APIs. Keep the existing module structure: private implementation modules are
  underscore-prefixed (`_module.py`) and the public API is exported from the package `__init__.py`.
- Signal processing algorithms are tpcp algorithms derived from the base classes in `biopsykit.signals`
  (`_base.py`, `_base_extraction.py` and the modality-specific `_base*.py`). Actions return `self`, store results in
  attributes with a trailing underscore, and must not modify constructor parameters.
- Do not change numerical behavior of published algorithms without being asked. If a change alters results, say so
  explicitly and add or update a test that pins the expected values.
  - If a change can alter numerical results, check whether the example/test data actually exercise the changed code
    path (e.g., a sample exactly on a subphase boundary). If not, add a small synthetic case that does, and report
    the effect on it.
  - When reporting numbers, name the exact data source and configuration (loader function or file, subjects, phases,
    parameters) so others can reproduce them. Example: in #131/#134 the example data never hit a boundary, and numbers
    from the Protocol_Example files were reported as "example data", which led to a wrong CHANGELOG count.
- Missing data propagates as NaN and never raises for results that have one value per subject, phase, or feature:
  NaN values or NaN time points give NaN for the affected outputs and leave all other results unchanged. Exception:
  operations that cannot produce a defined output from incomplete input (e.g., plots) raise `ValueError` with a
  message that names the missing data. Never drop missing samples silently. Otherwise, raise `ValueError` only for
  invalid input, e.g., infinite values, non-increasing times, or impossible parameter combinations.
- Prefer pandas/NumPy vectorized code; use label-based indexing (`.loc`) instead of positional assumptions on
  DataFrame indices.
- Folder loaders list files with `biopsykit.utils.file_handling._glob_files` instead of `Path.glob`, so macOS
  AppleDouble files (`._*`) are skipped.

## Tests and data

- Add or update tests in `tests` for every behavior change. Put algorithm tests in `tests/test_algorithms` and
  classification reporting tests (e.g., `SklearnPipelinePermuter` candidate summaries) in `tests/test_classification`.
- Use the existing test data in `tests/test_data` and the `biopsykit.example_data` helpers. Do not download data or
  pretrained models in tests unless the test already does so.
- `biopsykit.example_data` reads from the repository's `example_data/` folder when running from a source checkout
  (including worktrees), so no network is needed there. For other installs it downloads each file from GitHub on first
  use and caches it in `~/.biopsykit_data` (no environment variable), so a first run needs network access.
- Plotting tests use the non-interactive backend (`matplotlib.use("Agg")`) and close their figures.

## Changes and documentation

- Record user-facing changes in `CHANGELOG.md` under the upcoming version, using the existing format
  (`### New Features`, `### Changes`, `### Bugfixes`, `### Internal Changes`, each entry prefixed with the module, e.g.
  `` `biopsykit.signals.icg`: ``).
- Keep `README.md` and `CONTRIBUTING.md` in line with the uv-based workflow.

## Handoff between agents

- Keep a `HANDOFF.md` in the root of your worktree (it is git-ignored, never commit it).
- If it exists when you start, read it first and continue from there.
- Update it after each meaningful step and before you stop for any reason (finished, blocked, usage or rate
  limit): goal, what is done, what is open, decisions made and why, commands/tests run with results, next step.
- If you learn something that holds for the whole repository (e.g., a test needs `ffmpeg`), propose an addition to
  `AGENTS.md` in your final report instead of editing it.
- Several agents may run in parallel on one machine. Use `mktemp -d` for scratch files and probe scripts instead of
  fixed paths like `/tmp/cmp.py`.

## Change size and workflow

The orchestrator assigns each subtask to one of three lanes and names the lane in the plan:

- **Direct to main**, only after the user approved that specific change. Use it for docs, comments, typos,
  `CHANGELOG.md`, `AGENTS.md`/`README.md`/`CONTRIBUTING.md`, CI or tooling configuration, test-only changes, or
  a code fix of at most about 20 changed lines in one module. Do not use it if the change alters public APIs,
  numerical or scientific results, or dependencies. Work in a worktree on a branch based on the current
  `origin/main`, perform the applicable local checks under Commands (including its prose-only Markdown exception),
  show the diff, and after the OK push with
  `git push origin HEAD:main` (fast-forward only).
- **Small PR**: up to about 150 changed lines in one module, no API change. One worker and one review round.
  Further rounds only for blocking findings.
- **Full PR**: everything else, and always when numerical results, public APIs, or dependencies change.

## Git and pull requests

- Work only on your own feature branch (in a worktree). Do not commit or push to `main`, except for direct-to-main
  changes the user approved explicitly (see "Change size and workflow"). Never rebase or force-push `main`.
- Commit in logical chunks with imperative commit messages.
- Push your branch and open a pull request only when told to. Then use `git push -u origin <branch>` and
  `gh pr create --draft`; the PR description lists what changed and why, tests run with results, and open questions.
- Never merge PRs, mark them ready for review, force-push to shared branches, or delete remote branches.
- Never commit generated files (`docs/_build`, `coverage.xml`, `.coverage`, `dist`) or `HANDOFF.md`.
