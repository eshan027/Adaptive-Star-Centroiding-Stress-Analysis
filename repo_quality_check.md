# Repository Quality Check

## Scope

Target repository:

`github_repo_adaptive_star_centroiding`

This repository was prepared as a clean public research-code package for the project:

**Adaptive Star-Centroiding Algorithm Selection and Stress-Test Analysis Under Simulated Spaceborne Noise**

## Checks Performed

| Check | Status | Notes |
| --- | --- | --- |
| No large raw generated datasets included | Pass | Full benchmark and stress-test output trees were excluded. |
| No Python bytecode caches included | Pass | `__pycache__` folders were removed after syntax/help checks. |
| No local virtual environment included | Pass | `.venv/` and `venv/` are ignored and were not copied. |
| No copied `.git` metadata | Pass | Source `.git` folders were not copied. A fresh Git repo may be initialized separately. |
| No credentials detected in text files | Pass | Searched for common credential patterns in source/docs/config. |
| No avoidable absolute local drive paths in README/scripts/config | Pass | Script defaults and examples were changed to relative paths. |
| README commands are valid entrypoint commands | Pass | `scripts/run_pipeline.py --help` and `scripts/run_stress_tests.py --help` both ran successfully. |
| Python syntax check | Pass | All copied Python files passed `py_compile` using explicit file paths. |
| requirements.txt matches imports | Pass | Includes `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`, and `joblib`. |
| Selected figures exist | Pass | All selected paper figures were copied into `figures/`. |
| Paper PDF exists if available | Pass | `paper/fixed_star_centroiding_paper.pdf` was copied. |
| Overleaf ZIP exists if available | Pass | `paper/paper_latex_package_overleaf.zip` was copied. |

## Included Paper Figures

- `figures/error_runtime_pareto.png`
- `figures/oracle_selection_agreement.png`
- `figures/near_oracle_threshold_plot.png`
- `figures/feature_importance.png`
- `figures/combined_stress_test_multipanel.png`

## Intentionally Excluded

- Full generated benchmark folders.
- Full stress-test result folders.
- Intermediate markdown draft folders.
- Raw generated image datasets.
- Model artifacts generated during experiments.
- Python cache files.
- Local environments and IDE metadata.
- LaTeX build artifacts.

## Remaining Manual Steps

1. Review the repository once in GitHub preview.
2. Add the final preprint/publication URL to `README.md` when available.
3. Confirm author affiliation and paper PDF status before public release.
4. Optionally add a DOI from Zenodo after the GitHub repository is created.
5. Push the repository to `https://github.com/eshan027/adaptive-star-centroiding-stress-analysis` when ready.
