from __future__ import annotations

import unittest

from src.recommendations import get_suggested_actions


class SuggestedActionTests(unittest.TestCase):
    def test_known_product_returns_multiple_policy_qualified_actions(self) -> None:
        actions = get_suggested_actions("Credit card")

        self.assertGreaterEqual(len(actions), 3)
        self.assertTrue(all(action.strip() for action in actions))
        self.assertTrue(any("bank policy" in action for action in actions))

    def test_unknown_product_fails_explicitly(self) -> None:
        with self.assertRaisesRegex(ValueError, "No review playbook"):
            get_suggested_actions("Unknown product")


if __name__ == "__main__":
    unittest.main()
