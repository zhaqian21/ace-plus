# Counterfactual pruning: formula / Qwen/Qwen3-14B

- Playbook: `/content/work/playbooks/qwen3_14b_formula_best_playbook.txt` (36 rules)
- Valuation pool: 300 held-out questions, full-playbook score 67.67%
- Valuation: 8 waves x 6 groups x 30 questions, group size 6, beta=0.2, alpha=0.2
- Test: 200 questions; CI = paired bootstrap 95% vs. full

| Variant | Rules | Tokens | Token change | Accuracy | Diff vs full | 95% CI | W/L | Exact match | Exact diff [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| full | 36 | 3267 | - | 71.00% | - | - | - | 71.00% (142) | - |
| low_lcb | 24 | 2287 | -30.0% | 71.00% | +0.00 | [-3.50, +3.50] | 6/6 | 71.00% (142) | +0.0 [-3.5, +3.5] |
| high_lcb | 24 | 2086 | -36.1% | 69.00% | -2.00 | [-5.50, +1.50] | 5/9 | 69.00% (138) | -2.0 [-5.5, +1.5] |
| random | 24 | 2162 | -33.8% | 74.50% | +3.50 | [-0.50, +7.50] | 12/5 | 74.50% (149) | +3.5 [-0.5, +7.5] |
| counts | 11 | 1149 | -64.8% | 72.00% | +1.00 | [-3.50, +5.50] | 12/10 | 72.00% (144) | +1.0 [-3.5, +5.5] |
