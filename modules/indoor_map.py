"""General-purpose graph-based indoor map, route planning, and turn-by-turn directions."""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any


class IndoorMap:
    """Weighted graph connecting indoor locations through corridors, doors, junctions, and transitions."""

    def __init__(
        self,
        name: str = "Indoor Map",
        building_type: str = "Other Indoor Building",
        environment_id: str = "",
        is_scale_calibrated: bool = False,
        scale_factor: float = 1.0,
    ) -> None:
        self.name = name
        self.building_type = building_type
        self.environment_id = environment_id
        self.is_scale_calibrated = bool(is_scale_calibrated)
        self.scale_factor = float(scale_factor)
        self.locations: dict[str, dict[str, Any]] = {}
        self.connections: dict[str, dict[str, float]] = {}
        self.edge_details: dict[tuple[str, str], dict[str, Any]] = {}

    def add_location(
        self,
        location_id: str,
        name: str,
        image_path: str | None = None,
        floor: str = "Ground",
        category: str = "Room",
        description: str = "",
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        reference_images: list[dict[str, Any]] | None = None,
        node_source: str = "manual",
        confirmed: bool = True,
        map_id: str = "",
        qr_code: str = "",
    ) -> None:
        if not location_id or not str(location_id).strip():
            raise ValueError("location_id must be a non-empty string.")
        if location_id in self.locations:
            raise ValueError(f"Location already exists: {location_id}")

        self.locations[location_id] = {
            "name": name,
            "image_path": image_path,
            "floor": floor,
            "category": category,
            "description": description,
            "x": float(x) if x is not None else None,
            "y": float(y) if y is not None else None,
            "z": float(z) if z is not None else None,
            "reference_images": list(reference_images or []),
            "node_source": str(node_source or "manual"),
            "confirmed": bool(confirmed),
            "map_id": str(map_id or ""),
            "qr_code": str(qr_code or "").strip(),
        }
        self.connections[location_id] = {}

    def connect(
        self,
        location_a: str,
        location_b: str,
        distance: float = 1.0,
        connection_type: str = "corridor",
        bidirectional: bool = True,
        accessible: bool = True,
        notes: str = "",
        disabled: bool = False,
        node_source: str = "manual",
        confirmed: bool = True,
    ) -> None:
        if location_a not in self.locations or location_b not in self.locations:
            raise ValueError("Both locations must exist before connecting them.")
        if location_a == location_b:
            raise ValueError("Cannot connect a location to itself.")
        if distance <= 0:
            raise ValueError("Distance must be greater than zero.")

        dist = float(distance)
        detail = {
            "distance": dist,
            "connection_type": str(connection_type or "corridor").lower(),
            "bidirectional": bool(bidirectional),
            "accessible": bool(accessible),
            "notes": str(notes or ""),
            "disabled": bool(disabled),
            "node_source": str(node_source or "manual"),
            "confirmed": bool(confirmed),
        }
        self.connections[location_a][location_b] = dist
        self.edge_details[(location_a, location_b)] = dict(detail)
        if bidirectional:
            self.connections[location_b][location_a] = dist
            self.edge_details[(location_b, location_a)] = dict(detail)

    def validate_heuristic_admissibility(self) -> tuple[bool, list[str]]:
        """Verify every edge weight >= straight-line Euclidean distance between node coords."""
        violations: list[str] = []
        for (u, v), detail in self.edge_details.items():
            loc_u = self.locations.get(u, {})
            loc_v = self.locations.get(v, {})
            if (
                loc_u.get("x") is not None
                and loc_u.get("y") is not None
                and loc_v.get("x") is not None
                and loc_v.get("y") is not None
            ):
                euclid = math.hypot(loc_v["x"] - loc_u["x"], loc_v["y"] - loc_u["y"])
                if detail["distance"] + 1e-6 < euclid:
                    violations.append(
                        f"Edge ({u} -> {v}) weight {detail['distance']:.3f} < straight-line {euclid:.3f}."
                    )
        return len(violations) == 0, violations

    def _compute_heuristic_scale(self) -> float:
        """Return admissible heuristic scale (1.0 when edge weights >= straight-line distance)."""
        ratios: list[float] = []
        for (u, v), detail in self.edge_details.items():
            loc_u = self.locations.get(u, {})
            loc_v = self.locations.get(v, {})
            if (
                loc_u.get("x") is not None
                and loc_u.get("y") is not None
                and loc_v.get("x") is not None
                and loc_v.get("y") is not None
            ):
                euclid = math.hypot(loc_v["x"] - loc_u["x"], loc_v["y"] - loc_u["y"])
                if euclid > 1e-6:
                    ratios.append(detail["distance"] / euclid)
        if not ratios:
            return 0.0
        min_ratio = min(ratios)
        return 1.0 if min_ratio >= 1.0 - 1e-6 else min_ratio

    def _heuristic(self, node_a: str, node_b: str, scale: float) -> float:
        if scale <= 0.0:
            return 0.0
        loc_a = self.locations[node_a]
        loc_b = self.locations[node_b]
        if loc_a.get("x") is None or loc_a.get("y") is None or loc_b.get("x") is None or loc_b.get("y") is None:
            return 0.0
        return math.hypot(loc_b["x"] - loc_a["x"], loc_b["y"] - loc_a["y"]) * scale

    def find_route(
        self,
        source: str,
        destination: str,
        algorithm: str = "dijkstra",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
        avoid_nodes: set[str] | None = None,
    ) -> list[str]:
        """Find the lowest-cost route between source and destination using Dijkstra or A*."""
        if source not in self.locations or destination not in self.locations:
            return []
        if avoid_nodes and (source in avoid_nodes or destination in avoid_nodes):
            return []
        if source == destination:
            return [source]

        algo = algorithm.strip().lower()
        use_astar = algo in {"a*", "astar"}
        h_scale = self._compute_heuristic_scale() if use_astar else 0.0
        blocked_edges = avoid_edges or set()
        blocked_nodes = avoid_nodes or set()

        queue: list[tuple[float, float, str]] = [(self._heuristic(source, destination, h_scale), 0.0, source)]
        costs: dict[str, float] = {source: 0.0}
        previous: dict[str, str] = {}

        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost != costs.get(current):
                continue
            if current == destination:
                path = [destination]
                while path[-1] != source:
                    path.append(previous[path[-1]])
                return list(reversed(path))

            for neighbor, distance in self.connections[current].items():
                if neighbor in blocked_nodes:
                    continue
                if (current, neighbor) in blocked_edges:
                    continue
                detail = self.edge_details.get((current, neighbor), {})
                if detail.get("disabled", False):
                    continue
                if accessible_only and not detail.get("accessible", True):
                    continue
                if avoid_stairs and detail.get("connection_type", "") == "stairs":
                    continue
                new_cost = cost + distance
                if new_cost < costs.get(neighbor, float("inf")):
                    costs[neighbor] = new_cost
                    previous[neighbor] = current
                    priority = new_cost + (self._heuristic(neighbor, destination, h_scale) if use_astar else 0.0)
                    heapq.heappush(queue, (priority, new_cost, neighbor))

        return []

    def route_distance(self, route: list[str]) -> float:
        """Compute total weighted cost along a node route."""
        if len(route) < 2:
            return 0.0
        total = 0.0
        for u, v in zip(route, route[1:]):
            if v not in self.connections.get(u, {}):
                return float("inf")
            total += self.connections[u][v]
        return float(total)

    def find_alternative_routes(
        self,
        source: str,
        destination: str,
        k: int = 3,
        algorithm: str = "dijkstra",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
    ) -> list[list[str]]:
        """Return up to k shortest loopless routes using Yen's algorithm."""
        if k <= 0:
            return []
        base_avoid = set(avoid_edges or set())
        first = self.find_route(
            source,
            destination,
            algorithm=algorithm,
            accessible_only=accessible_only,
            avoid_stairs=avoid_stairs,
            avoid_edges=base_avoid,
        )
        if not first:
            return []
        if source == destination or k == 1:
            return [first]

        accepted: list[list[str]] = [first]
        candidates: list[tuple[float, list[str]]] = []
        seen_paths: set[tuple[str, ...]] = {tuple(first)}

        for _ in range(1, k):
            prev_path = accepted[-1]
            for idx in range(len(prev_path) - 1):
                spur_node = prev_path[idx]
                root_path = prev_path[: idx + 1]

                removed_edges: set[tuple[str, str]] = set(base_avoid)
                for path in accepted:
                    if len(path) > idx and path[: idx + 1] == root_path:
                        removed_edges.add((path[idx], path[idx + 1]))

                removed_nodes = set(root_path[:-1])
                spur_path = self.find_route(
                    spur_node,
                    destination,
                    algorithm=algorithm,
                    accessible_only=accessible_only,
                    avoid_stairs=avoid_stairs,
                    avoid_edges=removed_edges,
                    avoid_nodes=removed_nodes,
                )
                if spur_path:
                    total_path = root_path[:-1] + spur_path
                    key = tuple(total_path)
                    if key not in seen_paths:
                        seen_paths.add(key)
                        heapq.heappush(candidates, (self.route_distance(total_path), total_path))

            if not candidates:
                break
            _, next_best = heapq.heappop(candidates)
            accepted.append(next_best)

        return accepted

    def get_route_names(self, route: list[str]) -> list[str]:
        return [self.locations[location_id]["name"] for location_id in route if location_id in self.locations]

    def describe_segments(self, route: list[str]) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        for u, v in zip(route, route[1:]):
            loc_u = self.locations[u]
            loc_v = self.locations[v]
            detail = self.edge_details.get((u, v), {})
            segments.append(
                {
                    "from_id": u,
                    "from_name": loc_u["name"],
                    "from_floor": loc_u.get("floor", "Ground"),
                    "to_id": v,
                    "to_name": loc_v["name"],
                    "to_floor": loc_v.get("floor", "Ground"),
                    "distance": float(detail.get("distance", self.connections[u][v])),
                    "connection_type": detail.get("connection_type", "corridor"),
                    "accessible": bool(detail.get("accessible", True)),
                    "notes": detail.get("notes", ""),
                }
            )
        return segments

    def _turn_hint(self, prev_id: str, curr_id: str, next_id: str) -> str:
        a, b, c = self.locations[prev_id], self.locations[curr_id], self.locations[next_id]
        if any(node.get("x") is None or node.get("y") is None for node in (a, b, c)):
            return ""
        v1x, v1y = b["x"] - a["x"], b["y"] - a["y"]
        v2x, v2y = c["x"] - b["x"], c["y"] - b["y"]
        if (v1x == 0 and v1y == 0) or (v2x == 0 and v2y == 0):
            return ""
        cross = v1x * v2y - v1y * v2x
        dot = v1x * v2x + v1y * v2y
        angle = math.degrees(math.atan2(cross, dot))
        # Standard image/screen or Cartesian awareness: positive cross is counter-clockwise (left in math coords)
        if abs(angle) <= 22:
            return "Continue straight"
        if 22 < angle <= 65:
            return "Bear left"
        if 65 < angle <= 135:
            return "Turn left"
        if -65 <= angle < -22:
            return "Bear right"
        if -135 <= angle < -65:
            return "Turn right"
        return "Turn around"

    def generate_directions(self, route: list[str]) -> list[str]:
        """Generate understandable step-by-step navigation instructions for a graph route."""
        if not route:
            return ["No navigable route found between the selected locations."]
        if any(loc_id not in self.locations for loc_id in route):
            return ["Route references unknown location IDs."]
        if len(route) == 1:
            loc = self.locations[route[0]]
            return [f"You are already at {loc['name']} (Floor: {loc.get('floor', 'Ground')})."]

        start_loc = self.locations[route[0]]
        unit_word = "m" if self.is_scale_calibrated else "units"
        steps: list[str] = [f"Start at {start_loc['name']} (Floor: {start_loc.get('floor', 'Ground')})."]

        for idx, (u, v) in enumerate(zip(route, route[1:])):
            loc_u = self.locations[u]
            loc_v = self.locations[v]
            detail = self.edge_details.get((u, v), {})
            dist = float(detail.get("distance", self.connections[u][v]))
            conn_type = detail.get("connection_type", "corridor")
            notes = detail.get("notes", "")

            turn_prefix = ""
            if idx > 0:
                hint = self._turn_hint(route[idx - 1], u, v)
                if hint:
                    turn_prefix = f"{hint} and "

            floor_u = str(loc_u.get("floor", "Ground"))
            floor_v = str(loc_v.get("floor", "Ground"))

            if conn_type in {"stairs", "elevator", "escalator", "ramp"}:
                action = f"use the {conn_type}"
                if floor_u != floor_v:
                    action += f" from Floor {floor_u} to Floor {floor_v}"
            elif conn_type == "door":
                action = "pass through the door"
            else:
                action = f"follow the {conn_type}"

            step = f"{turn_prefix.capitalize() if turn_prefix else ''}{action if turn_prefix else action.capitalize()} for {dist:.1f} {unit_word} to {loc_v['name']}"
            if floor_u != floor_v and conn_type not in {"stairs", "elevator", "escalator", "ramp"}:
                step += f" (Floor {floor_v})"
            if notes:
                step += f" — {notes}"
            steps.append(step + ".")

        dest_loc = self.locations[route[-1]]
        steps.append(f"Arrive at {dest_loc['name']} (Floor: {dest_loc.get('floor', 'Ground')}).")
        return steps

    def plan_route(
        self,
        source: str,
        destination: str,
        algorithm: str = "dijkstra",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
        max_alternatives: int = 3,
    ) -> dict[str, Any]:
        """Plan primary and alternative routes with status diagnostics and step-by-step directions."""
        if source not in self.locations or destination not in self.locations:
            return {
                "found": False,
                "status": "invalid_location",
                "message": "Selected source or destination does not exist in this indoor map.",
                "algorithm": algorithm,
                "route": [],
                "route_names": [],
                "total_distance": 0.0,
                "is_scale_calibrated": self.is_scale_calibrated,
                "segments": [],
                "directions": [],
                "alternatives": [],
            }

        if source == destination:
            name = self.locations[source]["name"]
            return {
                "found": True,
                "status": "same_location",
                "message": f"Source and destination are both '{name}'.",
                "algorithm": algorithm,
                "route": [source],
                "route_names": [name],
                "total_distance": 0.0,
                "is_scale_calibrated": self.is_scale_calibrated,
                "segments": [],
                "directions": self.generate_directions([source]),
                "alternatives": [],
            }

        routes = self.find_alternative_routes(
            source,
            destination,
            k=max(1, max_alternatives),
            algorithm=algorithm,
            accessible_only=accessible_only,
            avoid_stairs=avoid_stairs,
            avoid_edges=avoid_edges,
        )
        if not routes:
            # Check if a non-accessible route exists when accessible_only / avoid_stairs / avoid_edges is active
            if (accessible_only or avoid_stairs or avoid_edges) and self.find_route(
                source, destination, algorithm=algorithm, accessible_only=False, avoid_stairs=False
            ):
                status = "blocked_by_accessibility"
                message = "No route matches the active accessibility / avoid-stairs / disabled-edge filters."
            else:
                status = "disconnected"
                message = (
                    f"'{self.locations[source]['name']}' and '{self.locations[destination]['name']}' "
                    "are disconnected in the current indoor map."
                )
            return {
                "found": False,
                "status": status,
                "message": message,
                "algorithm": algorithm,
                "route": [],
                "route_names": [],
                "total_distance": 0.0,
                "is_scale_calibrated": self.is_scale_calibrated,
                "segments": [],
                "directions": [message],
                "alternatives": [],
            }

        primary = routes[0]
        alternatives_payload = []
        for alt in routes[1:]:
            alternatives_payload.append(
                {
                    "route": alt,
                    "route_names": self.get_route_names(alt),
                    "total_distance": round(self.route_distance(alt), 2),
                    "segments": self.describe_segments(alt),
                    "directions": self.generate_directions(alt),
                }
            )

        return {
            "found": True,
            "status": "ok",
            "message": f"Route found with {len(primary) - 1} segment(s).",
            "algorithm": algorithm,
            "route": primary,
            "route_names": self.get_route_names(primary),
            "total_distance": round(self.route_distance(primary), 2),
            "is_scale_calibrated": self.is_scale_calibrated,
            "segments": self.describe_segments(primary),
            "directions": self.generate_directions(primary),
            "alternatives": alternatives_payload,
        }

    def find_nearest_by_category(
        self,
        source: str,
        keywords: tuple[str, ...],
        algorithm: str = "A*",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Find the shortest-path reachable location matching any category/name keyword."""
        if source not in self.locations:
            return {"found": False, "destination_id": None, "message": "Invalid starting location."}
        terms = [k.lower() for k in keywords if k]
        candidates = [
            lid
            for lid, loc in self.locations.items()
            if any(t in str(loc.get("category", "")).lower() or t in str(loc.get("name", "")).lower() for t in terms)
        ]
        if not candidates:
            return {
                "found": False,
                "destination_id": None,
                "message": f"No registered location matches ({', '.join(keywords)}).",
            }

        best_plan: dict[str, Any] | None = None
        best_dest: str | None = None
        for cid in candidates:
            plan = self.plan_route(
                source,
                cid,
                algorithm=algorithm,
                accessible_only=accessible_only,
                avoid_stairs=avoid_stairs,
                avoid_edges=avoid_edges,
                max_alternatives=1,
            )
            if not plan["found"]:
                continue
            if best_plan is None or plan["total_distance"] < best_plan["total_distance"]:
                best_plan = plan
                best_dest = cid

        if best_plan is None or best_dest is None:
            return {
                "found": False,
                "destination_id": None,
                "message": f"No reachable location matching ({', '.join(keywords)}) under active filters.",
            }
        return {"found": True, "destination_id": best_dest, "plan": best_plan}

    def check_route_deviation(
        self,
        planned_route: list[str],
        current_location_id: str,
        destination_id: str | None = None,
        algorithm: str = "dijkstra",
        accessible_only: bool = False,
        avoid_stairs: bool = False,
        avoid_edges: set[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Evaluate user progress against a planned route and recalculate on deviation."""
        if not planned_route:
            if destination_id and current_location_id in self.locations and destination_id in self.locations:
                replanned = self.plan_route(
                    current_location_id,
                    destination_id,
                    algorithm=algorithm,
                    accessible_only=accessible_only,
                    avoid_stairs=avoid_stairs,
                    avoid_edges=avoid_edges,
                )
                return {
                    "status": "rerouted" if replanned["found"] else "disconnected",
                    "deviated": True,
                    "message": "Planned route from newly identified location.",
                    "plan": replanned,
                }
            return {"status": "no_route", "deviated": False, "message": "No active route to evaluate.", "plan": None}

        target = destination_id or planned_route[-1]
        if current_location_id == target:
            return {
                "status": "arrived",
                "deviated": False,
                "message": f"Destination '{self.locations.get(target, {}).get('name', target)}' reached.",
                "plan": self.plan_route(
                    target,
                    target,
                    algorithm=algorithm,
                    accessible_only=accessible_only,
                    avoid_stairs=avoid_stairs,
                    avoid_edges=avoid_edges,
                ),
            }

        if current_location_id in planned_route:
            idx = planned_route.index(current_location_id)
            remaining = planned_route[idx:]
            return {
                "status": "on_route",
                "deviated": False,
                "message": f"On planned route ({len(remaining) - 1} segment(s) remaining).",
                "plan": {
                    "found": True,
                    "status": "ok",
                    "message": "Continuing on active route.",
                    "algorithm": algorithm,
                    "route": remaining,
                    "route_names": self.get_route_names(remaining),
                    "total_distance": round(self.route_distance(remaining), 2),
                    "is_scale_calibrated": self.is_scale_calibrated,
                    "segments": self.describe_segments(remaining),
                    "directions": self.generate_directions(remaining),
                    "alternatives": [],
                },
            }

        replanned = self.plan_route(
            current_location_id,
            target,
            algorithm=algorithm,
            accessible_only=accessible_only,
            avoid_stairs=avoid_stairs,
            avoid_edges=avoid_edges,
        )
        return {
            "status": "rerouted" if replanned["found"] else "disconnected",
            "deviated": True,
            "message": (
                f"Deviation detected at '{self.locations.get(current_location_id, {}).get('name', current_location_id)}'. "
                "Route recalculated."
                if replanned["found"]
                else "Deviation detected, and no route back to the destination was found."
            ),
            "plan": replanned,
        }

    def get_connected_components(self) -> list[list[str]]:
        """Return undirected connected components for map diagnostics."""
        undirected: dict[str, set[str]] = {loc: set() for loc in self.locations}
        for u, neighbors in self.connections.items():
            for v in neighbors:
                undirected[u].add(v)
                undirected[v].add(u)

        visited: set[str] = set()
        components: list[list[str]] = []
        for loc in self.locations:
            if loc in visited:
                continue
            comp: list[str] = []
            q = deque([loc])
            visited.add(loc)
            while q:
                curr = q.popleft()
                comp.append(curr)
                for nxt in undirected[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            components.append(comp)
        return components

    def find_isolated_locations(self) -> list[str]:
        """Return locations that have no incoming or outgoing connections."""
        has_edge: set[str] = set()
        for u, neighbors in self.connections.items():
            if neighbors:
                has_edge.add(u)
                has_edge.update(neighbors.keys())
        return [loc for loc in self.locations if loc not in has_edge]

    def to_dict(self) -> dict[str, Any]:
        seen_edges: set[tuple[str, str, bool]] = set()
        edges: list[dict[str, Any]] = []
        for (u, v), detail in self.edge_details.items():
            bidir = bool(detail.get("bidirectional", True))
            key = (min(u, v), max(u, v), True) if bidir else (u, v, False)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            edges.append(
                {
                    "source_id": u,
                    "target_id": v,
                    "distance": detail["distance"],
                    "connection_type": detail["connection_type"],
                    "bidirectional": bidir,
                    "accessible": detail["accessible"],
                    "notes": detail["notes"],
                    "disabled": detail.get("disabled", False),
                    "node_source": detail.get("node_source", "manual"),
                    "confirmed": detail.get("confirmed", True),
                }
            )
        return {
            "environment": {
                "environment_id": self.environment_id,
                "name": self.name,
                "building_type": self.building_type,
                "is_scale_calibrated": self.is_scale_calibrated,
                "scale_factor": self.scale_factor,
            },
            "locations": [{"location_id": loc_id, **meta} for loc_id, meta in self.locations.items()],
            "connections": edges,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IndoorMap":
        env = data.get("environment") or {}
        indoor_map = cls(
            name=str(env.get("name") or "Indoor Map"),
            building_type=str(env.get("building_type") or "Other Indoor Building"),
            environment_id=str(env.get("environment_id") or ""),
            is_scale_calibrated=bool(env.get("is_scale_calibrated", False)),
            scale_factor=float(env.get("scale_factor", 1.0)),
        )
        for item in data.get("locations", []):
            indoor_map.add_location(
                location_id=str(item["location_id"]),
                name=str(item["name"]),
                image_path=item.get("image_path"),
                floor=str(item.get("floor") or "Ground"),
                category=str(item.get("category") or "Room"),
                description=str(item.get("description") or ""),
                x=item.get("x"),
                y=item.get("y"),
                z=item.get("z"),
                reference_images=item.get("reference_images"),
                node_source=str(item.get("node_source") or "manual"),
                confirmed=bool(item.get("confirmed", True)),
                map_id=str(item.get("map_id") or ""),
                qr_code=str(item.get("qr_code") or ""),
            )
        for edge in data.get("connections", []):
            indoor_map.connect(
                location_a=str(edge["source_id"]),
                location_b=str(edge["target_id"]),
                distance=float(edge.get("distance", 1.0)),
                connection_type=str(edge.get("connection_type") or "corridor"),
                bidirectional=bool(edge.get("bidirectional", True)),
                accessible=bool(edge.get("accessible", True)),
                notes=str(edge.get("notes") or ""),
                disabled=bool(edge.get("disabled", False)),
                node_source=str(edge.get("node_source") or "manual"),
                confirmed=bool(edge.get("confirmed", True)),
            )
        return indoor_map
