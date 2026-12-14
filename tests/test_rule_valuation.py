"""Offline unit tests for ace.core.rule_valuation (no API calls).

Run with:  python -m unittest tests.test_rule_valuation -v
"""
import unittest

from ace.core.rule_valuation import (
    PlaybookRuleSet,
    UCBRuleValuator,
    leave_out_reward,
    paired_bootstrap_ci,
    select_prune_ids,
)

PLAYBOOK = """## STRATEGIES & INSIGHTS

[sai-00001] helpful=3 harmful=0 :: Always convert millions to units.
[sai-00002] helpful=0 harmful=0 :: Untagged rule.

## CODE SNIPPETS & TEMPLATES

[code-00003] helpful=1 harmful=2 :: Example code:
    x = 1
    y = 2
[code-00004] helpful=0 harmful=0 :: Another untagged rule.
"""


class TestPlaybookRuleSet(unittest.TestCase):
    def test_parse_ids_and_sections(self):
        rs = PlaybookRuleSet(PLAYBOOK)
        self.assertEqual(rs.bullet_ids, ["sai-00001", "sai-00002", "code-00003", "code-00004"])
        self.assertEqual(rs.bullets["code-00003"].section, "CODE SNIPPETS & TEMPLATES")
        self.assertEqual(rs.bullets["sai-00001"].helpful, 3)

    def test_render_without_exclusions_is_lossless(self):
        self.assertEqual(PlaybookRuleSet(PLAYBOOK).render(), PLAYBOOK)

    def test_render_drops_bullet_and_continuation_lines(self):
        out = PlaybookRuleSet(PLAYBOOK).render(exclude=["code-00003"])
        self.assertNotIn("code-00003", out)
        self.assertNotIn("x = 1", out)
        self.assertIn("code-00004", out)
        self.assertIn("## CODE SNIPPETS & TEMPLATES", out)  # headers are kept

    def test_counter_pruned_ids(self):
        # negative (harmful > helpful) and untagged bullets
        self.assertEqual(PlaybookRuleSet(PLAYBOOK).counter_pruned_ids(),
                         ["sai-00002", "code-00003", "code-00004"])

    def test_plain_bullets_without_counters(self):
        text = "## STRATEGIES AND HARD RULES\n[shr-00001] Look at API docs first.\n\n[shr-00005] Small code chunks.\n"
        rs = PlaybookRuleSet(text)
        self.assertEqual(rs.bullet_ids, ["shr-00001", "shr-00005"])
        self.assertFalse(rs.bullets["shr-00001"].has_counters)
        self.assertEqual(rs.counter_pruned_ids(), [])  # no counters -> nothing to prune by counts
        self.assertNotIn("shr-00001", rs.render(exclude=["shr-00001"]))
        self.assertEqual(rs.render(), text)


class TestUCBRuleValuator(unittest.TestCase):
    def test_default_group_size(self):
        self.assertEqual(UCBRuleValuator.default_group_size(102), 10)
        self.assertEqual(UCBRuleValuator.default_group_size(1), 1)

    def test_unpulled_rules_are_selected_first_and_groups_are_disjoint(self):
        ids = [f"r{i}" for i in range(9)]
        v = UCBRuleValuator(ids, seed=0)
        first = v.select_groups(group_size=3, num_groups=3)
        flat = [r for g in first for r in g]
        self.assertEqual(sorted(flat), sorted(ids))
        for g in first:
            v.update(g, 0.5)
        self.assertTrue(all(v.stats[r].n == 1 for r in ids))

    def test_update_running_mean_then_ema(self):
        v = UCBRuleValuator(["a"], alpha=0.2)
        v.update(["a"], 1.0)   # step = max(0.2, 1/1) = 1 -> mu = 1.0
        self.assertAlmostEqual(v.stats["a"].mu, 1.0)
        v.update(["a"], 0.0)   # step = max(0.2, 1/2) = 0.5 -> mu = 0.5
        self.assertAlmostEqual(v.stats["a"].mu, 0.5)

    def test_lcb_ranks_consistently_useful_rule_higher(self):
        v = UCBRuleValuator(["good", "bad"], beta=0.2)
        for _ in range(5):
            v.update(["good"], 0.6)
            v.update(["bad"], 0.4)
        ranking = v.ranking()
        self.assertEqual(ranking[0][0], "good")
        self.assertLess(v.lcb("good"), v.stats["good"].mu)

    def test_rewards_are_clipped(self):
        v = UCBRuleValuator(["a"])
        v.update(["a"], 3.0)
        self.assertEqual(v.stats["a"].rewards[-1], 1.0)


class TestRewardsAndStats(unittest.TestCase):
    def test_leave_out_reward(self):
        reward, delta = leave_out_reward([True, True, False, True], [True, False, False, True])
        self.assertAlmostEqual(delta, 0.25)
        self.assertAlmostEqual(reward, 0.625)
        reward, delta = leave_out_reward([False], [True])  # removing the group helped
        self.assertAlmostEqual(reward, 0.0)

    def test_leave_out_reward_partial_credit(self):
        # FiNER-style tag accuracy per question
        reward, delta = leave_out_reward([1.0, 0.75], [0.5, 0.75])
        self.assertAlmostEqual(delta, 0.25)
        self.assertAlmostEqual(reward, 0.625)

    def test_select_prune_ids(self):
        ranking = [("a", 0.9), ("b", 0.5), ("c", 0.2)]
        self.assertEqual(select_prune_ids(ranking, 1 / 3, "low"), ["c"])
        self.assertEqual(select_prune_ids(ranking, 1 / 3, "high"), ["a"])
        self.assertEqual(len(select_prune_ids(ranking, 2 / 3, "random", seed=1)), 2)
        self.assertEqual(select_prune_ids(ranking, 0.0, "low"), [])

    def test_paired_bootstrap_ci(self):
        treat = [True] * 60 + [False] * 40
        ctrl = [True] * 50 + [False] * 50
        res = paired_bootstrap_ci(treat, ctrl, num_resamples=2000, seed=0)
        self.assertAlmostEqual(res["diff"], 0.10)
        self.assertLessEqual(res["ci_low"], 0.10)
        self.assertGreaterEqual(res["ci_high"], 0.10)
        self.assertEqual(res["wins"], 10)
        self.assertEqual(res["losses"], 0)

    def test_paired_bootstrap_ci_partial_credit(self):
        res = paired_bootstrap_ci([1.0, 0.5, 0.75], [0.75, 0.5, 1.0], num_resamples=500, seed=0)
        self.assertAlmostEqual(res["diff"], 0.0)
        self.assertEqual(res["wins"], 1)
        self.assertEqual(res["losses"], 1)


if __name__ == "__main__":
    unittest.main()
