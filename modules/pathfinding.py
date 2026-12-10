from __future__ import annotations
import heapq
import math


def _as_grid(grid):
    return grid.tolist() if hasattr(grid, "tolist") else grid


def _valid(grid, row, col):
    return 0 <= row < len(grid) and 0 <= col < len(grid[0]) and int(grid[row][col]) == 0


def astar(grid, start, goal, allow_diagonal=True):
    """Return a lowest-cost path as (row, col) cells, or [] if none exists."""
    grid = _as_grid(grid)
    if not grid or not grid[0]:
        return []
    start, goal = tuple(start), tuple(goal)
    if not _valid(grid, *start) or not _valid(grid, *goal):
        return []
    moves = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1)]
    if allow_diagonal:
        moves += [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]

    def heuristic(a, b):
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        return math.hypot(dr, dc) if allow_diagonal else dr + dc

    queue = [(heuristic(start, goal), 0.0, start)]
    costs = {start: 0.0}
    previous = {}
    while queue:
        _, cost, current = heapq.heappop(queue)
        if cost != costs.get(current):
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return list(reversed(path))
        for dr, dc, step_cost in moves:
            nr, nc = current[0] + dr, current[1] + dc
            if not _valid(grid, nr, nc):
                continue
            if (
                dr
                and dc
                and (
                    _valid(grid, current[0] + dr, current[1]) is False
                    or _valid(grid, current[0], current[1] + dc) is False
                )
            ):
                continue
            candidate = cost + step_cost
            neighbor = (nr, nc)
            if candidate < costs.get(neighbor, float("inf")):
                costs[neighbor] = candidate
                previous[neighbor] = current
                heapq.heappush(queue, (candidate + heuristic(neighbor, goal), candidate, neighbor))
    return []


def dijkstra(grid, start, goal, allow_diagonal=True):
    """Dijkstra baseline for comparing shortest grid paths."""
    grid = _as_grid(grid)
    if not grid or not grid[0]:
        return []
    start, goal = tuple(start), tuple(goal)
    if not _valid(grid, *start) or not _valid(grid, *goal):
        return []
    moves = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1)]
    if allow_diagonal:
        moves += [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    queue = [(0.0, start)]
    costs = {start: 0.0}
    previous = {}
    while queue:
        cost, current = heapq.heappop(queue)
        if cost != costs.get(current):
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return list(reversed(path))
        for dr, dc, weight in moves:
            nr, nc = current[0] + dr, current[1] + dc
            if not _valid(grid, nr, nc):
                continue
            if (
                dr
                and dc
                and (not _valid(grid, current[0] + dr, current[1]) or not _valid(grid, current[0], current[1] + dc))
            ):
                continue
            nxt = (nr, nc)
            candidate = cost + weight
            if candidate < costs.get(nxt, float("inf")):
                costs[nxt] = candidate
                previous[nxt] = current
                heapq.heappush(queue, (candidate, nxt))
    return []


def path_cost(path):
    return sum(math.sqrt(2) if a[0] != b[0] and a[1] != b[1] else 1.0 for a, b in zip(path, path[1:]))
