# Benchmark Key Results

Validated fast-mode benchmark summary:

- Base images: 300
- Noisy images: 16,800
- Cached centroid evaluations: 50,400
- Fast-mode algorithms: COG, weighted centroiding, iterative refinement

## Mean Centroid Error

| Method | Mean error (px) | Mean runtime (ms) | Mean oracle gap (px) |
| --- | ---: | ---: | ---: |
| Static COG | 13.131 | 0.330 | 0.389 |
| Adaptive ML | 13.086 | 0.388 | 0.344 |
| Utility regression ML | 13.079 | 0.385 | 0.337 |
| Oracle | 12.742 | 0.459 | 0.000 |

## Interpretation

The adaptive methods produce statistically significant but numerically modest mean-error improvements over static COG. The stronger evidence is improved oracle agreement and near-oracle behavior under varying simulated noise conditions.
