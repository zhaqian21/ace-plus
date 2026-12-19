# Counterfactual pruning: formula / LongCat-2.5

- Playbook: `D:\调研\ace\results\formula_longcat25_seed42\ace_run_20261209_132017_formula_offline\best_playbook.txt` (102 rules)
- Valuation pool: 300 held-out questions, full-playbook accuracy 90.67%
- Valuation: 8 waves x 10 groups x 30 questions, group size 10, beta=0.2, alpha=0.2
- Test: 200 questions; CI = paired bootstrap 95% vs. full

| Variant | Rules | Tokens | Token change | Accuracy | Diff vs full | 95% CI | W/L |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| full | 102 | 12252 | - | 85.00% (170) | - | - | - |
| low_lcb | 68 | 8343 | -31.9% | 85.00% (170) | +0.0 | [-3.5, +3.5] | 7/7 |
| high_lcb | 68 | 7783 | -36.5% | 84.00% (168) | -1.0 | [-5.0, +3.0] | 7/9 |
| random | 68 | 8201 | -33.1% | 83.50% (167) | -1.5 | [-5.0, +2.0] | 5/8 |
| counts | 38 | 4203 | -65.7% | 86.00% (172) | +1.0 | [-2.5, +4.5] | 8/6 |
