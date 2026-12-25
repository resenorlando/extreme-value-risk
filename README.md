# Extreme value risk in global equity indices

[![Estimator validation](https://github.com/resenorlando/extreme-value-risk/actions/workflows/validate.yml/badge.svg)](https://github.com/resenorlando/extreme-value-risk/actions/workflows/validate.yml)

An Extreme Value Theory study of daily equity index losses, with full-sample VaR and
expected shortfall estimates and an out-of-sample 99% VaR backtest.

For the S&P 500, the estimated 99.9% daily loss is **7.63% under EVT** and **3.78%
under a Gaussian model**. Conditional EVT was the only model whose 99% VaR coverage
test failed to reject it across all five indices. Its exceptions still clustered on
four of the five indices.

![S&P 500 returns and one-day VaR forecasts in the out-of-sample backtest](figures/var_backtest_SP500.png)

[Full results](results/results.md) · [Machine-readable results](results/results.json) · [Reproduce the study](#reproduce-the-study)

## Questions

1. How heavy are the tails, really? Estimate the tail index and the generalised Pareto shape for
 five global equity indices.
2. How badly does the Gaussian assumption understate extreme risk? Compare VaR and ES across
 Gaussian, Historical and EVT models.
3. Which model actually works out of sample? Backtest one-day 99% VaR over about 4,000 unseen
 days with the Kupiec and Christoffersen coverage tests.

## Data

Yahoo Finance daily adjusted closes (archived in `data/`, pulled with `src/fetch_data.py`).
The study covers the S&P 500, Nasdaq Composite, Russell 2000, FTSE 100 and Nikkei 225.
The archived sample spans September 2006 to September 2026, with about 5,000 daily
log returns per index.

These are non-tradable indices, not execution vehicles; a real book would use the ETF (SPY, say)
and pay spread and financing. Adjusted closes are a total-return proxy. There is no intraday or
order-book data here, so this is a study of risk, and it makes no market-making or capacity
claim.

## Method

| Component | What it does | File |
|---|---|---|
| Hill estimator | Tail index from the k largest losses | `evt.py::hill_estimator` |
| Hill plot | Tail index vs k, which exposes the threshold-choice problem | `evt.py::hill_plot` |
| Peaks Over Threshold (POT) | Fits a Generalised Pareto Distribution to exceedances by MLE | `evt.py::pot_fit` |
| EVT VaR / ES | Closed-form tail quantile and expected shortfall from the POT fit | `evt.py::pot_var/pot_es` |
| EWMA volatility | RiskMetrics lambda 0.94, causal, used by the conditional models | `evt.py::ewma_vol` |
| Conditional EVT | McNeil-Frey style: EWMA filter, EVT on the residuals, rescale by today's vol | `var_backtest.py` |
| Coverage tests | Kupiec (unconditional coverage) and Christoffersen (clustering) | `var_backtest.py` |
| Stationary bootstrap | Politis-Romano block bootstrap for confidence intervals | `evt.py::bootstrap_ci` |

Everything is causal. The VaR used on day t is estimated only from data up to day t-1 (expanding
window, about four years of warm-up, monthly POT refits). The estimators are first checked on
synthetic data with known answers (`src/tests_evt.py`): Hill recovers 3.00 on Pareto(3), the POT
MLE recovers 0.30 on GPD(0.3), and the Kupiec test rejects at the right rate. Two more tests
shock future returns and confirm past forecasts do not move.

## Results

### The tails are power laws, not Gaussian
Left-tail index across the five indices (Hill, top 2%): about 2.8 to 3.3, the near-cubic tail
documented by Gopikrishnan et al. (1999). This is a regularity at that cutoff, not a universal
law, and Hill estimates move with the threshold. Every generalised Pareto shape is clearly
positive (0.13 to 0.27), so the tails are heavy by a second method too. Figures:
`figures/hill_plot_SP500.png`, `figures/gpd_tailfit_SP500.png`, `figures/tail_index_bars.png`.

### Gaussian VaR understates the extremes
One-day S&P 500 VaR, as a percentage loss (full-sample descriptive estimates):

| Confidence | EVT | Gaussian | ratio |
|---|---|---|---|
| 99% | 3.74% | 2.83% | 1.32x |
| 99.9% | 7.63% | 3.78% | 2.02x |

The gap widens the further into the tail you go, which is exactly where a risk model needs to
hold up. The pattern is consistent across all five indices (roughly 1.8x to 2.0x at 99.9%).

### Out of sample, only the conditional EVT model holds its coverage
One-day 99% VaR, about 4,000 out-of-sample days, S&P 500 (target exception rate 1.00%):

| Model | Exc. rate | Kupiec p | Christoffersen p | verdict |
|---|---|---|---|---|
| Gaussian (static) | 1.14% | 0.378 | <0.001 | rejected |
| Historical (static) | 0.40% | <0.001 | 0.001 | rejected |
| EVT (static) | 0.40% | <0.001 | 0.001 | rejected |
| Conditional Gaussian (RiskMetrics) | 2.26% | <0.001 | 0.074 | rejected |
| Conditional EVT (McNeil-Frey style) | 1.07% | 0.674 | <0.001 | rejected on independence |

You need both ingredients. Static EVT gets the shape right but, being unconditional, mistimes
risk and bunches its breaches in crises. Conditional Gaussian scales with volatility but its
thin tail still lets through too many breaches (2.26%). Conditional EVT is the only model whose
unconditional coverage is not rejected on any of the five indices (a test can only fail to
reject, never prove). It is not a clean win: it still fails the independence test on four of the
five (breaches stay somewhat clustered, S&P 500 p below 0.001), and it passes both tests on only
one index, the Russell 2000 (Kupiec 0.57, Christoffersen 0.10). Conditioning on volatility fixes
coverage but not the clustering, which points to a faster GARCH filter next.

## Limitations and next steps
- Conditional EVT still shows some breach clustering. That is the lag in the EWMA volatility
 estimate; a GJR-GARCH filter, which reacts faster and captures the leverage effect, is the
 obvious next step.
- Tail-index point estimates move with the threshold. I report a range and show the Hill plot
 rather than picking a flattering number. The GPD shape is the more stable statistic.
- Hill (about 2.9) and the GPD-implied index (about 5) differ because they weight the tail
 differently, and because unconditional estimates are inflated by volatility clustering.
- Non-tradable indices, no costs modelled. This measures risk; it is not a trading strategy.

## Reproduce the study

From the repository root, install the dependencies and run the existing estimator
checks before rebuilding the study. Python 3.12 is used in CI.

```bash
python -m pip install -r requirements.txt
python src/tests_evt.py
python src/run_study.py
```

The study uses the tracked [price snapshot](data/) and writes to [results/](results/)
and [figures/](figures/). Run `python src/fetch_data.py` only when deliberately
refreshing the sample from Yahoo Finance.

## References
Hill (1975); Pickands (1975); Kupiec (1995); Christoffersen (1998); McNeil and Frey (2000);
McNeil, Frey and Embrechts, Quantitative Risk Management; Politis and Romano (1994);
Gopikrishnan et al. (1999).

## License

The code is released under the [MIT License](LICENSE). The index prices in `data/` come
from Yahoo Finance and are not covered by it.
