# Counterfactual pruning: finer / Qwen/Qwen3-14B

- Playbook: `/content/work/playbooks/qwen3_14b_finer_best_playbook.txt` (106 rules)
- Valuation pool: 498 held-out questions, full-playbook score 64.76%
- Valuation: 5 waves x 10 groups x 30 questions, group size 10, beta=0.2, alpha=0.2
- Test: 441 questions; CI = paired bootstrap 95% vs. full

| Variant | Rules | Tokens | Token change | TagAcc | Diff vs full | 95% CI | W/L | Exact match | Exact diff [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| full | 106 | 8722 | - | 63.95% | - | - | - | 29.71% (131) | - |
| low_lcb | 71 | 5989 | -31.3% | 62.53% | -1.42 | [-4.02, +1.25] | 77/82 | 26.53% (117) | -3.2 [-6.6, +0.2] |
| high_lcb | 71 | 5780 | -33.7% | 60.15% | -3.80 | [-6.24, -1.36] | 62/94 | 27.21% (120) | -2.5 [-6.1, +1.1] |
| random | 71 | 5815 | -33.3% | 59.18% | -4.76 | [-7.26, -2.27] | 61/102 | 26.53% (117) | -3.2 [-6.8, +0.2] |
| counts | 23 | 1819 | -79.1% | 61.85% | -2.10 | [-4.42, +0.23] | 77/107 | 27.44% (121) | -2.3 [-6.1, +1.6] |
