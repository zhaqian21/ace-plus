"""
Counterfactual (leave-out) rule valuation for ACE playbooks.

ACE tracks ``helpful`` / ``harmful`` counters that are self-reported by the
LLM during reflection. In practice most bullets are never tagged (they stay at
``helpful=0 harmful=0``), and pruning by these counters removes rules that
influence the generator implicitly, which hurts accuracy.

This module estimates the *empirical* utility of each bullet instead, following
the bandit-guided leave-out valuation of RACE (Chen et al., arXiv:2612.03366):

1. Pick a small group of bullets with an Upper Confidence Bound (UCB) rule
   (never-probed bullets first).
2. Remove the whole group from the playbook and re-evaluate the generator on a
   batch of held-out questions.
3. Turn the accuracy drop into a reward ``q = clip(0.5 + 0.5 * delta, 0, 1)``
   and update every bullet in the group with an exponential moving average.
4. Rank bullets by their Lower Confidence Bound (LCB), a conservative utility
   estimate, and prune the lowest-ranked ones.

Differences from RACE (documented on purpose):
- RACE values rules *during* training with one sample per step. Here the
  playbook is frozen (post-hoc valuation), so each probe uses a batch of
  held-out questions, which lowers reward variance.
- The EMA step uses ``alpha_t = max(alpha, 1 / n_i)``, i.e. a plain running
  mean for the first ``1 / alpha`` probes and an EMA afterwards, so that the
  neutral prior does not dominate when each rule is probed only a few times.

The module is pure Python (no API calls) so it can be unit-tested offline.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_BULLET_RE = re.compile(r"^\[([^\]]+)\]\s*helpful=(\d+)\s*harmful=(\d+)\s*::\s*(.*)$")
# Bullets without ACE counters, e.g. AppWorld playbooks: "[shr-00001] content"
_PLAIN_BULLET_RE = re.compile(r"^\[([a-z]{2,}-\d+)\]\s+(.*)$")


# ---------------------------------------------------------------------------
# Playbook parsing / rendering
# ---------------------------------------------------------------------------

@dataclass
class Bullet:
    """A single playbook bullet."""

    bullet_id: str
    section: str
    helpful: int
    harmful: int
    content: str
    has_counters: bool = True


class PlaybookRuleSet:
    """
    Line-preserving view of an ACE playbook.

    Every line is assigned to the bullet that owns it (bullet lines and any
    continuation lines that follow them) or to ``None`` for section headers and
    blank lines. Rendering with ``exclude`` drops the owned lines of the
    excluded bullets and keeps everything else byte-for-byte.
    """

    def __init__(self, playbook_text: str):
        self.text = playbook_text
        self.lines: List[str] = playbook_text.split("\n")
        self.owner: List[Optional[str]] = []
        self.bullets: Dict[str, Bullet] = {}
        self.order: List[str] = []

        section = ""
        current: Optional[str] = None
        for line in self.lines:
            stripped = line.strip()
            match = _BULLET_RE.match(stripped)
            plain = None if match else _PLAIN_BULLET_RE.match(stripped)
            if stripped.startswith("#"):
                section = stripped.lstrip("#").strip()
                current = None
                self.owner.append(None)
            elif match or plain:
                bullet_id = (match or plain).group(1)
                if bullet_id in self.bullets:
                    # Duplicate ids are rare; keep the first and treat the rest
                    # as continuation lines so rendering stays lossless.
                    self.owner.append(current)
                    continue
                self.bullets[bullet_id] = Bullet(
                    bullet_id=bullet_id,
                    section=section,
                    helpful=int(match.group(2)) if match else 0,
                    harmful=int(match.group(3)) if match else 0,
                    content=match.group(4) if match else plain.group(2),
                    has_counters=bool(match),
                )
                self.order.append(bullet_id)
                current = bullet_id
                self.owner.append(bullet_id)
            elif stripped == "":
                current = None
                self.owner.append(None)
            else:
                # Continuation of the previous bullet (e.g. multi-line code).
                self.owner.append(current)

    @property
    def bullet_ids(self) -> List[str]:
        return list(self.order)

    def render(self, exclude: Iterable[str] = ()) -> str:
        """Return the playbook text without the excluded bullets."""
        excluded = set(exclude)
        if not excluded:
            return self.text
        kept = [
            line for line, owner in zip(self.lines, self.owner)
            if owner is None or owner not in excluded
        ]
        return "\n".join(kept)

    def counter_pruned_ids(self) -> List[str]:
        """
        Bullets a naive counter-based pruner would remove: those with
        ``harmful > helpful`` (negative) or ``helpful == harmful == 0``
        (never tagged). This mirrors the pruning baseline in RACE, Fig. 3.
        """
        return [
            b.bullet_id for b in (self.bullets[i] for i in self.order)
            if b.has_counters and (b.harmful > b.helpful or (b.helpful == 0 and b.harmful == 0))
        ]


# ---------------------------------------------------------------------------
# UCB-guided leave-out valuation
# ---------------------------------------------------------------------------

@dataclass
class RuleStat:
    """Running utility statistics for one bullet."""

    mu: float = 0.5
    n: int = 0
    rewards: List[float] = field(default_factory=list)


class UCBRuleValuator:
    """
    Bandit-guided leave-out valuation over a fixed set of rule ids.

    Args:
        rule_ids: Ids of the rules to value.
        beta: Exploration coefficient of the confidence bonus
            ``b_i = beta * sqrt(log(T + 1) / max(1, n_i))``.
        alpha: EMA step size (see module docstring for the warm-up rule).
        init_mu: Prior utility for never-probed rules (0.5 = neutral).
        seed: Seed for tie-breaking among never-probed rules.
    """

    def __init__(
        self,
        rule_ids: Sequence[str],
        beta: float = 0.2,
        alpha: float = 0.2,
        init_mu: float = 0.5,
        seed: int = 42,
    ):
        if not rule_ids:
            raise ValueError("UCBRuleValuator needs at least one rule id")
        self.rule_ids: List[str] = list(rule_ids)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.init_mu = float(init_mu)
        self.rng = random.Random(seed)
        self.stats: Dict[str, RuleStat] = {rid: RuleStat(mu=self.init_mu) for rid in self.rule_ids}

    # -- confidence bounds ---------------------------------------------------
    @property
    def total_pulls(self) -> int:
        return sum(s.n for s in self.stats.values())

    def bonus(self, rule_id: str) -> float:
        n = self.stats[rule_id].n
        return self.beta * math.sqrt(math.log(self.total_pulls + 1) / max(1, n))

    def ucb(self, rule_id: str) -> float:
        return self.stats[rule_id].mu + self.bonus(rule_id)

    def lcb(self, rule_id: str) -> float:
        return self.stats[rule_id].mu - self.bonus(rule_id)

    # -- selection -----------------------------------------------------------
    @staticmethod
    def default_group_size(num_rules: int) -> int:
        """RACE uses k = max(1, floor(sqrt(M)))."""
        return max(1, int(math.floor(math.sqrt(num_rules))))

    def select_groups(self, group_size: int, num_groups: int = 1) -> List[List[str]]:
        """
        Select ``num_groups`` disjoint groups of ``group_size`` rules.

        Never-probed rules come first (in random order); the remaining slots
        are filled by descending UCB score.
        """
        group_size = max(1, min(group_size, len(self.rule_ids)))
        num_groups = max(1, min(num_groups, len(self.rule_ids) // group_size))

        unpulled = [rid for rid in self.rule_ids if self.stats[rid].n == 0]
        self.rng.shuffle(unpulled)
        pulled = [rid for rid in self.rule_ids if self.stats[rid].n > 0]
        # Random jitter breaks exact UCB ties without biasing the ranking.
        pulled.sort(key=lambda rid: (self.ucb(rid), self.rng.random()), reverse=True)

        ranked = unpulled + pulled
        needed = group_size * num_groups
        chosen = ranked[:needed]
        return [chosen[g * group_size:(g + 1) * group_size] for g in range(num_groups)]

    # -- updates -------------------------------------------------------------
    def update(self, group: Iterable[str], reward: float) -> None:
        """Apply one grouped leave-out reward to every rule in ``group``."""
        reward = min(1.0, max(0.0, float(reward)))
        for rid in group:
            stat = self.stats[rid]
            stat.n += 1
            step = max(self.alpha, 1.0 / stat.n)
            stat.mu = (1.0 - step) * stat.mu + step * reward
            stat.rewards.append(reward)

    # -- reporting -----------------------------------------------------------
    def ranking(self) -> List[Tuple[str, float]]:
        """Rules sorted by LCB, highest (most reliably useful) first."""
        return sorted(((rid, self.lcb(rid)) for rid in self.rule_ids), key=lambda x: x[1], reverse=True)

    def to_dict(self) -> Dict:
        return {
            "beta": self.beta,
            "alpha": self.alpha,
            "init_mu": self.init_mu,
            "total_pulls": self.total_pulls,
            "rules": {
                rid: {
                    **asdict(self.stats[rid]),
                    "ucb": self.ucb(rid),
                    "lcb": self.lcb(rid),
                }
                for rid in self.rule_ids
            },
        }


def leave_out_reward(full_scores: Sequence[float], sub_scores: Sequence[float]) -> Tuple[float, float]:
    """
    Grouped leave-out reward on a batch of questions.

    Scores are per-question values in [0, 1] (0/1 correctness, or partial
    credit such as FiNER tag accuracy). ``delta`` is the mean score drop
    caused by removing the group (positive = the group was helping). Returns
    ``(reward, delta)`` with ``reward = clip(0.5 + 0.5 * delta, 0, 1)`` as in
    RACE Eq. (4).
    """
    if len(full_scores) != len(sub_scores) or not full_scores:
        raise ValueError("full_scores and sub_scores must be non-empty and aligned")
    delta = sum(float(f) - float(s) for f, s in zip(full_scores, sub_scores)) / len(full_scores)
    return min(1.0, max(0.0, 0.5 + 0.5 * delta)), delta


# ---------------------------------------------------------------------------
# Pruning selection and paired statistics
# ---------------------------------------------------------------------------

def select_prune_ids(
    ranking: Sequence[Tuple[str, float]],
    fraction: float,
    strategy: str = "low",
    seed: int = 42,
) -> List[str]:
    """
    Pick which rules to remove.

    Args:
        ranking: ``[(rule_id, lcb), ...]`` sorted by LCB descending.
        fraction: Share of rules to remove (0-1).
        strategy: ``low`` (remove lowest LCB), ``high`` (remove highest LCB,
            a sanity-check control) or ``random`` (control).
    """
    ids = [rid for rid, _ in ranking]
    k = int(round(len(ids) * fraction))
    if k <= 0:
        return []
    if strategy == "low":
        return ids[-k:]
    if strategy == "high":
        return ids[:k]
    if strategy == "random":
        rng = random.Random(seed)
        return rng.sample(ids, k)
    raise ValueError(f"Unknown prune strategy: {strategy}")


def paired_bootstrap_ci(
    treatment: Sequence[float],
    control: Sequence[float],
    num_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired bootstrap confidence interval for the mean score difference
    ``mean(treatment) - mean(control)`` over the same questions. Scores may be
    0/1 correctness or partial credit in [0, 1].
    """
    if len(treatment) != len(control) or not treatment:
        raise ValueError("treatment and control must be non-empty and aligned")
    diffs = [float(t) - float(c) for t, c in zip(treatment, control)]
    n = len(diffs)
    rng = random.Random(seed)
    means = []
    for _ in range(num_resamples):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo_idx = int(((1.0 - confidence) / 2.0) * num_resamples)
    hi_idx = min(num_resamples - 1, int(((1.0 + confidence) / 2.0) * num_resamples))
    return {
        "diff": sum(diffs) / n,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
    }
