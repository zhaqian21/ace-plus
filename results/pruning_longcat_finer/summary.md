# Counterfactual pruning: finer / LongCat-2.5

- Playbook: `D:\调研\ace\results\finer_longcat25_seed42\ace_run_20261209_153950_finer_offline\best_playbook.txt` (102 rules)
- Valuation pool: 498 held-out questions, full-playbook score 79.62%
- Valuation: 5 waves x 10 groups x 30 questions, group size 10, beta=0.2, alpha=0.2
- Test: 441 questions; CI = paired bootstrap 95% vs. full

| Variant | Rules | Tokens | Token change | TagAcc | Diff vs full | 95% CI | W/L | Exact match | Exact diff [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| full | 102 | 10697 | - | 76.81% | - | - | - | 48.07% (212) | - |
| low_lcb | 68 | 7235 | -32.4% | 78.34% | +1.53 | [-0.28, +3.34] | 57/40 | 51.25% (226) | +3.2 [+0.2, +6.3] |
| high_lcb | 68 | 7173 | -32.9% | 76.13% | -0.68 | [-2.61, +1.25] | 41/43 | 46.94% (207) | -1.1 [-3.9, +1.8] |
| random | 68 | 7077 | -33.8% | 77.44% | +0.62 | [-1.30, +2.55] | 52/50 | 48.98% (216) | +0.9 [-2.3, +4.1] |
