from __future__ import annotations

import unittest

from ai_coding_control.virality import compute_tree_geometry


class TestTreeGeometry(unittest.TestCase):
    def test_pure_star_broadcast_approaches_two(self) -> None:
        # 1 个根节点 + 100 个第 1 层直接回复节点（典型星型广播）
        edges = [("root", f"c{i}") for i in range(100)]
        g = compute_tree_geometry("root", edges)
        self.assertEqual(g.node_count, 101)
        self.assertEqual(g.max_depth, 1)
        self.assertAlmostEqual(g.first_layer_share, 1.0)
        # 理论值：2 * 100 * 100 / (101 * 100) = 200 / 101 ≈ 1.9802
        self.assertAlmostEqual(g.structural_virality, 200.0 / 101.0, places=6)

    def test_linear_relay_chain_has_high_virality(self) -> None:
        # 单链 6 个节点：root -> n1 -> n2 -> n3 -> n4 -> n5，理论平均距离 (N + 1) / 3 = 7 / 3
        edges = [("root", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n4", "n5")]
        g = compute_tree_geometry("root", edges)
        self.assertEqual(g.node_count, 6)
        self.assertEqual(g.max_depth, 5)
        self.assertAlmostEqual(g.first_layer_share, 0.2)
        self.assertAlmostEqual(g.structural_virality, 7.0 / 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
