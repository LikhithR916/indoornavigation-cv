import unittest
from modules.navigation import instructions_from_path, navigation_status


class NavigationTests(unittest.TestCase):
    def test_turn_instructions(self):
        path = [(4, 2), (3, 2), (3, 1), (2, 1), (1, 1)]
        steps = instructions_from_path(path)
        self.assertIn("Turn left", steps)
        self.assertIn("Move forward", steps)
        self.assertEqual(steps[-1], "Destination reached")

    def test_blocked_status(self):
        self.assertEqual(navigation_status([])["status"], "Path blocked")

    def test_destination_status(self):
        self.assertIn("Destination reached", instructions_from_path([(1, 1)]))


if __name__ == "__main__":
    unittest.main()
