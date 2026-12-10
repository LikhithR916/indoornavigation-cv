import unittest
from modules.free_space import masks_to_occupancy, nearest_free_cell, build_free_space


class FreeSpaceTests(unittest.TestCase):
    def test_occupancy_convention(self):
        walk = [[True, True, False, False], [True, True, False, False]]
        blocked = [[False, False, True, True], [False, False, True, True]]
        grid = masks_to_occupancy(walk, blocked, 1, 2, walkable_threshold=0.5)
        self.assertEqual(grid, [[0, 1]])

    def test_nearest_free(self):
        self.assertEqual(nearest_free_cell([[1, 1, 1], [1, 0, 1]], (0, 0)), (1, 1))

    def test_no_free_cells(self):
        self.assertIsNone(nearest_free_cell([[1, 1], [1, 1]], (0, 0)))

    def test_heuristic_builds_conservative_camera_corridor(self):
        result = build_free_space((240, 320, 3), [], None, 12, 16)
        self.assertIn("heuristic", result["source"])
        self.assertEqual(len(result["occupancy"]), 12)
        self.assertEqual(len(result["occupancy"][0]), 16)
        self.assertEqual(result["occupancy"][0][0], 1)
        self.assertEqual(result["occupancy"][-2][8], 0)


if __name__ == "__main__":
    unittest.main()
