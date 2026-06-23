# Statistical Significance Summary

Paired statistical tests used per-sample centroid errors on the same images.

| Comparison | Mean error reduction (px) | Percentage reduction | Paired t-test p-value | Wilcoxon p-value |
| --- | ---: | ---: | ---: | ---: |
| Adaptive ML vs static COG | 0.045 | 0.345% | 1.17e-10 | 2.07e-187 |
| Utility regression ML vs static COG | 0.052 | 0.396% | 2.16e-24 | 2.61e-63 |

The improvements are statistically significant but modest in practical magnitude. The paper therefore emphasizes near-oracle behavior, oracle agreement, and accuracy/runtime trade-off rather than dramatic average-error reduction.
