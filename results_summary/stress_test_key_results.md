# Stress-Test Key Results

The stress tests were controlled discovery experiments separate from the main benchmark.

## Consolidated Discovery Counts

| Stress test | Discovery candidates | High severity | Sudden >2x jumps | Algorithm switches |
| --- | ---: | ---: | ---: | ---: |
| SNR | 370 | 278 | 209 | 92 |
| Artifact proximity | 115 | 110 | 103 | 5 |
| PSF mismatch | 3 | 1 | 1 | 2 |
| Total | 488 | 389 | 313 | 99 |

## Key Observations

- Low-SNR catastrophic regions were observed when star brightness was 30 counts, background level was 5 or 10 counts, and Gaussian noise sigma was 20 or 40 counts.
- Failure rate greater than 5 px crossed 50% for multiple algorithms in the low-SNR stress region.
- Artifact proximity produced strong centroid bias, especially for high-intensity cosmic-ray or hot-pixel artifacts.
- PSF sigma 3.0 with ellipticity 0.6 produced a weighted-to-iterative switching boundary.

These results support the adaptive-selection motivation by showing regimes where static algorithm choice can become fragile.
