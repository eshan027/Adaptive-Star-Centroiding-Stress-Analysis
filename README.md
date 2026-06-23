# Adaptive Star-Centroiding Algorithm Selection and Stress-Test Analysis Under Simulated Spaceborne Noise

This repository contains a simulation-based research benchmark for adaptive selection of star-centroiding algorithms under simulated spaceborne noise. The project compares static classical centroiding methods with lightweight adaptive selectors, then uses controlled stress tests to identify nonlinear failure boundaries and algorithm-switching regions.

<img width="2422" height="1957" alt="image" src="https://github.com/user-attachments/assets/a9065358-bb36-4b38-b5f1-af293d30f0fa" />


## Research Motivation

Star trackers require accurate centroid estimates while operating under runtime and implementation constraints. Classical methods such as center of gravity (COG), weighted centroiding, and iterative refinement can perform similarly in many regimes, but their relative behavior changes under low SNR, artifacts, motion blur, PSF mismatch, and other degradations. This repository studies whether a lightweight selector can choose among existing algorithms to approach oracle behavior without introducing heavy computational overhead.

## Key Findings

- Adaptive ML improved oracle selection agreement from **42.61%** for static COG to **63.84%**.
- Near-oracle behavior within **0.5 px** improved from **74.16%** for static COG to **84.09%** for adaptive ML.
- Mean-error improvement over static COG was statistically significant but modest.
- Utility regression reached the lowest mean error among adaptive methods in the validated fast-mode benchmark.
- Controlled stress tests revealed nonlinear low-SNR failure boundaries and algorithm-switching regions.

## Dataset Summary

- Base synthetic images: **300**
- Noisy images: **16,800**
- Cached centroid evaluations: **50,400**
- Noise levels: **7**
- Noise categories: Gaussian noise, hot pixels, dead pixels, cosmic rays, motion blur, and mixed noise cases.

The full generated datasets are intentionally not included in this repository. They can be regenerated using the scripts and configuration files.

## Algorithms

- Center of Gravity (COG)
- Weighted centroid
- Iterative refinement
- Adaptive ML selector
- Utility-regression selector

Gaussian fitting was evaluated earlier in the project but excluded from the final fast-mode benchmark because the final paper focuses on lightweight methods.

## Stress Tests

The repository includes a controlled stress-test runner for:

- Critical SNR threshold analysis
- Artifact proximity effects
- PSF mismatch effects
- Additional optional window-size and saturation/blooming tests in the script

## Limitations

- Simulation-only study.
- No flight validation.
- No real sensor calibration.
- No embedded hardware timing validation.
- Synthetic noise models may not capture all detector-specific behavior.
- Results should not be generalized to all sensors or missions without calibration and real-data validation.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How To Run

Quick smoke test:

```bash
python scripts/run_pipeline.py --config config/default_config.yaml --out outputs/smoke_test --num-images 20 --quick-selector --fast-mode --skip-plots --cv-folds 3
```

Full fast benchmark:

```bash
python scripts/run_pipeline.py --config config/default_config.yaml --out outputs/data_fast_300_v2 --num-images 300 --quick-selector --fast-mode --cv-folds 5 --output-summary
```

Reuse cached benchmark results for repeated reporting:

```bash
python scripts/run_pipeline.py --config config/default_config.yaml --out outputs/data_fast_300_v2 --num-images 300 --quick-selector --fast-mode --reuse-benchmark --cv-folds 5 --output-summary
```

Run a focused SNR stress test:

```bash
python scripts/run_stress_tests.py --config config/default_config.yaml --out outputs/stress_results_snr --stress-test snr --samples-per-condition 20
```

Run artifact and PSF stress tests:

```bash
python scripts/run_stress_tests.py --config config/default_config.yaml --out outputs/stress_results_artifact --stress-test artifact --samples-per-condition 20
python scripts/run_stress_tests.py --config config/default_config.yaml --out outputs/stress_results_psf --stress-test psf --samples-per-condition 20
```

## Paper and Figures

The `paper/` folder contains the current draft PDF and an Overleaf-ready LaTeX ZIP package when available. The `figures/` folder contains selected paper figures only, not the full result tree.

Paper link: **Current manuscript draft and LaTeX package are available in the `paper/` folder. Preprint/publication link will be added after formal release.**

## How To Cite

If you use this code or results, please cite this repository and the associated manuscript/preprint when available. Repository citation metadata is provided in `CITATION.cff`.

## License

This project is released under the MIT License. See `LICENSE`.
