# Data Sample

The full generated benchmark dataset is not included in this repository because it is reproducible and can become large.

To generate a tiny smoke-test dataset:

```bash
python scripts/run_pipeline.py --config config/default_config.yaml --out outputs/smoke_test --num-images 20 --quick-selector --fast-mode --skip-plots --cv-folds 3
```

To generate the validated-style fast benchmark:

```bash
python scripts/run_pipeline.py --config config/default_config.yaml --out outputs/data_fast_300_v2 --num-images 300 --quick-selector --fast-mode --cv-folds 5 --output-summary
```

Generated outputs are ignored by `.gitignore`.
