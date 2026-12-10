# Working on UltimateFCA

This repository reproduces a five-anchor study of local explanations for a random forest on MAGIC. Use the Python 3.12 editable installation in the [README](README.md#start-with-the-five-anchor-study). Run commands from the repository root with the virtual environment active.

## Where to make a change

| Task | Start here |
| --- | --- |
| Change box geometry, extent membership, or concept ordering | Read `src/pslime/intervals.py` and `src/pslime/lattice.py` alongside `tests/test_intervals.py` and `tests/test_lattice_and_tree.py`. |
| Change the local CART path | Use `src/pslime/tree_explainer.py`. Check boundary cases in `tests/test_lattice_and_tree.py`. |
| Change data loading or split validation | Read `src/pslime/data.py`, `tests/test_data.py`, and the [data notes](data/README.md). |
| Change construction, weighting, or selection in the reported study | Start in `experiments/coursework_v2/pipeline.py`. The [methods](docs/methods.md) define the selection and evaluation denominators. |
| Change a reproduction stage | Follow the command order in `experiments/run_all.py`. The concept diagrams come from `experiments/build_coursework_bundle.py`. The row 26 prefix analysis lives in `tools/prefix_coverage.py`. |

## Submission materials

The main notebook in `notebooks/` calls the experiment runner and reads its JSON outputs. Keep study logic in the Python modules. After changing the output schema, execute the notebook from a fresh kernel and check the curated examples in `examples/` against the new run. The report and presentation in `reports/` quote results from the same coursework protocol.

## Preserve the comparison

For a reproduction, keep the raw MAGIC bytes, frozen group assignments, anchor rows, and seeds. Fit preprocessing on training rows and keep selection and evaluation groups disjoint. Preserve float32 input semantics when comparing box bounds with tree thresholds. If a change deliberately revises the protocol, document it alongside the new results.

Keep abstentions in request totals. Compute agreement over covered evaluation rows and leave it undefined when coverage is zero. When reporting a change in agreement, include the correct and covered counts so a reader can distinguish a change in predictions from a change in which rows the rule covers.

## Verify the change

- Run `make check` for formatting, lint, and unit tests. Use `make format` to apply Ruff fixes.
- For changes affecting data, rules, or reported measurements, run `make example`. The `make reproduce` target runs the same six stages in a fresh directory under `artifacts/`.
- Run `python tools/verify_run.py PATH_TO_RUN` using the directory printed by the runner. This checks file integrity. To check a scientific result, compare the individual records in `coursework_v2/requests.json` with the [reported results](docs/results.md).
- Keep generated files with their run manifest under the ignored `artifacts/` directory. When reporting a reproduction, identify the command, package versions, run directory, denominators, and any discrepancies.
