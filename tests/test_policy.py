"""判定策略：可插拔性的回归测试。

守两件事：
1. 注册表里至少有两个策略，且 `build(adaptive=False/True)` 真的走不同策略；
2. 色度闸门对所有策略都生效（它不属于某个策略，是共享的后置规则）。
"""

from __future__ import annotations

import unittest

from tensorrife import schedule_build as sb
from tensorrife.domain import gap as gap_mod
from tensorrife.domain.policy import POLICIES, Thresholds, get_policy, names
from tests import fixtures


class RegistryTest(unittest.TestCase):
    def test_at_least_two_policies(self) -> None:
        self.assertGreaterEqual(len(POLICIES), 2, '可插拔的证明：至少两种规则共存')

    def test_names_listed(self) -> None:
        self.assertEqual(set(names()), {'adaptive', 'global'})

    def test_selector_matches_flag(self) -> None:
        self.assertIs(get_policy(True), POLICIES['adaptive'])
        self.assertIs(get_policy(False), POLICIES['global'])

    def test_policy_returns_masks_of_right_length(self) -> None:
        diffs, chroma = fixtures.on_twos(groups=6)
        gaps = gap_mod.make_gaps(diffs, chroma, scene_thr=20.0)
        opts = Thresholds(dup=0.5, scene=20.0, chroma=4.0)
        for name, policy in POLICIES.items():
            with self.subTest(policy=name):
                hold, cut = policy.classify(gaps, opts)
                self.assertEqual(len(hold), len(gaps))
                self.assertEqual(len(cut), len(gaps))
                self.assertTrue(all(isinstance(flag, bool) for flag in hold))


class PolicyDifferenceTest(unittest.TestCase):
    def test_global_needs_absolute_threshold(self) -> None:
        """噪声抬起来的"同一张画"（0.4）只有自适应能识别。"""
        diffs = [0.4 if i % 2 == 0 else 9.0 for i in range(20)]
        chroma = [0.0] * 20
        strict = sb.build(diffs, chroma=chroma, fps=60, out_fps=60,
                          dup_thr=0.1, scene_thr=20, adaptive=False)
        adaptive = sb.build(diffs, chroma=chroma, fps=60, out_fps=60,
                            dup_thr=0.1, scene_thr=20, adaptive=True)
        self.assertEqual(strict.holds, 0)
        self.assertEqual(adaptive.holds, 10)

    def test_build_adaptive_false_matches_global_policy(self) -> None:
        diffs = [0.4 if i % 3 == 0 else 7.0 for i in range(30)]
        chroma = [0.0] * 30
        sched = sb.build(diffs, chroma=chroma, fps=60, out_fps=60,
                         dup_thr=0.5, scene_thr=20, adaptive=False)
        gaps = gap_mod.make_gaps(diffs, chroma, 20.0)
        hold, _ = POLICIES['global'].classify(gaps, Thresholds(dup=0.5, scene=20.0))
        self.assertEqual(sched.hold_mask, hold)


class SharedGateTest(unittest.TestCase):
    def test_chroma_gate_applies_to_both_policies(self) -> None:
        diffs, chroma = fixtures.chroma_jump(at=5, length=12)
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive):
                sched = sb.build(diffs, chroma=chroma, fps=60, out_fps=60,
                                 dup_thr=0.5, scene_thr=20, adaptive=adaptive)
                self.assertFalse(sched.hold_mask[5],
                                 '颜色在变的间隙不该被任何策略判成重复')


if __name__ == '__main__':
    unittest.main()
