# Paired statistics

## Config comparisons (corpus unsupported rate)

| Comparison | n | Mean Δ (right − left) | 95% CI | Right better | Left better | Ties | Sign p (1-sided) | Wilcoxon p (2-sided) |
|---|:-:|---|---|:-:|:-:|:-:|---|---|
| A → C | 10 | -0.5676 | [-0.665, -0.4606] | 10 | 0 | 0 | 0.001 | 0.002 |
| A → F | 10 | -0.4994 | [-0.6047, -0.4063] | 10 | 0 | 0 | 0.001 | 0.002 |
| C → F | 10 | 0.0682 | [-0.0016, 0.1407] | 5 | 5 | 0 | 0.623 | 0.2324 |
| D → F | 10 | -0.0103 | [-0.1118, 0.0847] | 4 | 6 | 0 | 0.377 | 0.9219 |
| E → F | 10 | -0.0285 | [-0.0921, 0.0322] | 7 | 2 | 1 | 0.1719 | 0.3594 |

Negative Δ favours the right-hand config. Sign test is one-sided on the majority direction. Wilcoxon is two-sided and exact for n ≤ 20. Bootstrap: 10000 resamples, seed 42.

## Revision A/B (identical inputs, temperature 0)

| Comparison | n | Mean Δ (right − left) | 95% CI | Right better | Left better | Ties | Sign p (1-sided) | Wilcoxon p (2-sided) |
|---|:-:|---|---|:-:|:-:|:-:|---|---|
| revision: word_growth | 5 | -135.2 | [-181.8, -88.6] | 5 | 0 | 0 | 0.0312 | 0.0625 |
| revision: unsupported_rate | 5 | -0.1071 | [-0.1871, -0.0104] | 4 | 1 | 0 | 0.1875 | 0.1875 |
| revision: uncited_delta | 5 | -1.4 | [-3.2, 0.2] | 3 | 1 | 1 | 0.5 | 0.375 |
