# Interval pattern explanations on MAGIC

Can a short rule explain why a random forest called a simulated air shower a gamma event? This project builds local explanations from boxes over the ten MAGIC telescope features. It measures how many nearby events a box covers, how often the forest agrees inside it, and how the answer changes with the construction sample. A local CART path gives a readable comparison.

Developed by Daniil Vikulov for Ordered Sets for Data Analysis at HSE Faculty of Computer Science.

## Start with the five-anchor study

From the repository root on Linux or macOS with Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
make check
make example
```

The example trains the forest locally, generates the neighborhood samples and rules, and prints its output directory under `artifacts/`. MAGIC and its frozen group assignments are included. Open `coursework_v2/full_run.json` in the printed directory for totals, `coursework_v2/requests.json` for individual rules and abstentions, and `coursework_v1/order_26.svg` for an example concept order. The three seeds and three neighborhood constructions give 45 banks across five anchors. Each bank supplies the same points to the weighting comparison.

## Review the coursework

Start with the [four-page report](reports/report.pdf) or the [nine-slide presentation](reports/presentation.pdf). The [main notebook](notebooks/coursework.ipynb) runs the existing pipeline and follows one prediction from neighborhood labels through the ordered concepts to evaluation on separate rows. Its saved outputs are readable without running it.

To rerun the notebook, activate the editable development environment above, then run:

```sh
python -m pip install jupyterlab
python -m jupyterlab notebooks/coursework.ipynb
```

Choose **Run All Cells** with the project’s Python kernel. For examples without installation, inspect the [three rules for row 2](examples/row_2.json) and the [sampled concept order for row 26](examples/order_26.svg).

## What one explanation tells us

On event 2 the forest predicts hadron for a simulated gamma event. The following three rules explain that prediction using the same actual-neighbor construction, seed 0, unweighted selection, and 40 nearby evaluation events.

| Rule | Interval bounds | Evaluation events covered | Agreement with the forest among covered events |
|---|---:|---:|---:|
| Weak interval rule | 20 | 37/40 | 36/37 |
| Pure interval rule | 20 | 24/40 | 24/24 |
| Local CART path | 1 | 35/40 | 35/35 |

Here “pure” describes the construction sample. The weak rule covers two more evaluation events than the tree while requiring nineteen more bounds. Across the full study, 248 of 270 requests returned a rule and 22 abstained. Weighting selected the same weak boxes in all 45 paired comparisons. These five previously inspected anchors support a descriptive comparison. [Full weighting comparison and coverage results](docs/results.md) · [Methods and interpretation](docs/methods.md)

## Reproduce and verify

`make reproduce` runs the full coursework study in a fresh directory, including data checks, concept diagrams, the weighting comparison and the row 26 prefix analysis. Run `python tools/verify_run.py PATH_TO_RUN` on the printed directory to check the recorded files. The bundled data support offline runs after installation.

The assignment proposed ordered local concepts and a local-tree comparison. Prior student work also used interval closures and effective sample size. This implementation supplies the MAGIC experiment, frozen comparisons, and replay tools. [Course assignment](https://github.com/Al-Toretto/lime_fca/blob/1597e90a88e18eb119c44ef8db62c75ead058dd7/README.md) · [Denis Ushakov’s prior implementation report](https://github.com/DeNNazaVR/AI/blob/2300505daa33af4fb6a487af9f1e30fe42949b9c/final_report.md)

Project software uses the MIT License. R. Bock's MAGIC Gamma Telescope dataset uses CC BY 4.0. [Software license](LICENSE.md) · [Data attribution](data/README.md)

For implementation entry points and change-specific checks, see the [contributor guide](AGENTS.md).
