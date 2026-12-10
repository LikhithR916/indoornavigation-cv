import unittest
from modules.pathfinding import astar, dijkstra, path_cost


class PathfindingTests(unittest.TestCase):
    def test_open_grid(self):
        grid = [[0] * 5 for _ in range(5)]
        path = astar(grid, (4, 0), (0, 4), allow_diagonal=True)
        self.assertEqual(path[0], (4, 0))
        self.assertEqual(path[-1], (0, 4))
        self.assertEqual(len(path), 5)

    def test_avoids_wall_gap(self):
        grid = [[0] * 5 for _ in range(5)]
        for r in range(4):
            grid[r][2] = 1
        path = astar(grid, (4, 0), (0, 4), allow_diagonal=False)
        self.assertTrue(path)
        self.assertTrue(all(grid[r][c] == 0 for r, c in path))

    def test_no_path(self):
        grid = [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
        self.assertEqual(astar(grid, (0, 0), (0, 2)), [])
        self.assertEqual(dijkstra(grid, (0, 0), (0, 2)), [])

    def test_prevents_diagonal_corner_cutting(self):
        grid = [[0, 1], [1, 0]]
        self.assertEqual(astar(grid, (0, 0), (1, 1), allow_diagonal=True), [])
        self.assertEqual(dijkstra(grid, (0, 0), (1, 1), allow_diagonal=True), [])

    def test_astar_and_dijkstra_costs_match(self):
        grid = [[0] * 8 for _ in range(8)]
        for r in range(1, 7):
            grid[r][3] = 1
        grid[4][3] = 0
        a = astar(grid, (7, 0), (0, 7))
        d = dijkstra(grid, (7, 0), (0, 7))
        self.assertAlmostEqual(path_cost(a), path_cost(d))


if __name__ == "__main__":
    unittest.main()
