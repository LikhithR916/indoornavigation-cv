import unittest

from modules.indoor_map import IndoorMap


class IndoorMapTests(unittest.TestCase):
    def _build_sample_map(self) -> IndoorMap:
        m = IndoorMap(name="Central Hospital", building_type="Hospital", environment_id="hosp_1")
        m.add_location("lobby", "Main Lobby", floor="Ground", category="Lobby / Atrium", x=0.0, y=0.0)
        m.add_location("corridor_a", "West Corridor", floor="Ground", category="Corridor", x=10.0, y=0.0)
        m.add_location("stairs", "North Stairs", floor="Ground", category="Stairs", x=10.0, y=8.0)
        m.add_location("elevator", "Main Elevator", floor="Ground", category="Elevator", x=20.0, y=0.0)
        m.add_location("radiology", "Radiology Wing", floor="2", category="Ward / Clinic", x=20.0, y=10.0)
        m.add_location("cafeteria", "Cafeteria", floor="Ground", category="Other", x=10.0, y=-10.0)

        m.connect("lobby", "corridor_a", distance=10.0, connection_type="corridor")
        m.connect("corridor_a", "elevator", distance=10.0, connection_type="corridor")
        m.connect("elevator", "radiology", distance=12.0, connection_type="elevator", accessible=True)
        m.connect("corridor_a", "stairs", distance=8.0, connection_type="corridor")
        m.connect("stairs", "radiology", distance=6.0, connection_type="stairs", accessible=False)
        m.connect("lobby", "cafeteria", distance=14.0, connection_type="hallway")
        m.connect("cafeteria", "elevator", distance=15.0, connection_type="corridor")
        return m

    def test_validation_guards(self):
        m = IndoorMap()
        m.add_location("a", "Room A")
        with self.assertRaises(ValueError):
            m.add_location("a", "Duplicate")
        with self.assertRaises(ValueError):
            m.connect("a", "a", 1.0)
        with self.assertRaises(ValueError):
            m.connect("a", "missing", 1.0)
        m.add_location("b", "Room B")
        with self.assertRaises(ValueError):
            m.connect("a", "b", 0.0)

    def test_dijkstra_and_astar_find_optimal_route(self):
        m = self._build_sample_map()
        dijk = m.find_route("lobby", "radiology", algorithm="dijkstra")
        astar = m.find_route("lobby", "radiology", algorithm="astar")
        # Shortest overall is lobby -> corridor_a (10) -> stairs (8) -> radiology (6) = 24.0
        self.assertEqual(dijk, ["lobby", "corridor_a", "stairs", "radiology"])
        self.assertEqual(astar, dijk)
        self.assertAlmostEqual(m.route_distance(dijk), 24.0)

    def test_accessible_only_avoids_stairs(self):
        m = self._build_sample_map()
        plan = m.plan_route("lobby", "radiology", algorithm="astar", accessible_only=True)
        self.assertTrue(plan["found"])
        self.assertEqual(plan["route"], ["lobby", "corridor_a", "elevator", "radiology"])
        self.assertAlmostEqual(plan["total_distance"], 32.0)

    def test_blocked_by_accessibility(self):
        m = IndoorMap()
        m.add_location("g", "Ground")
        m.add_location("u", "Upper")
        m.connect("g", "u", distance=5.0, connection_type="stairs", accessible=False)
        plan = m.plan_route("g", "u", accessible_only=True)
        self.assertFalse(plan["found"])
        self.assertEqual(plan["status"], "blocked_by_accessibility")

    def test_alternative_routes_and_directions(self):
        m = self._build_sample_map()
        plan = m.plan_route("lobby", "radiology", max_alternatives=3)
        self.assertTrue(plan["found"])
        self.assertGreaterEqual(len(plan["alternatives"]), 1)
        self.assertLessEqual(plan["total_distance"], plan["alternatives"][0]["total_distance"])
        self.assertTrue(plan["directions"][0].startswith("Start at Main Lobby"))
        self.assertTrue(plan["directions"][-1].startswith("Arrive at Radiology Wing"))
        joined = " ".join(plan["directions"])
        self.assertIn("stairs", joined.lower())

    def test_disconnected_and_same_location(self):
        m = self._build_sample_map()
        m.add_location("annex", "Isolated Annex")
        self.assertEqual(m.find_isolated_locations(), ["annex"])
        disc = m.plan_route("lobby", "annex")
        self.assertFalse(disc["found"])
        self.assertEqual(disc["status"], "disconnected")

        same = m.plan_route("lobby", "lobby")
        self.assertTrue(same["found"])
        self.assertEqual(same["status"], "same_location")
        self.assertEqual(same["total_distance"], 0.0)

    def test_one_way_connection(self):
        m = IndoorMap()
        m.add_location("gate", "Security Gate")
        m.add_location("exit", "Exit Vestibule")
        m.connect("gate", "exit", distance=5.0, connection_type="door", bidirectional=False)
        self.assertEqual(m.find_route("gate", "exit"), ["gate", "exit"])
        self.assertEqual(m.find_route("exit", "gate"), [])

    def test_route_deviation_and_recalculation(self):
        m = self._build_sample_map()
        planned = ["lobby", "corridor_a", "elevator", "radiology"]

        on_route = m.check_route_deviation(planned, "corridor_a", destination_id="radiology")
        self.assertFalse(on_route["deviated"])
        self.assertEqual(on_route["status"], "on_route")
        self.assertEqual(on_route["plan"]["route"], ["corridor_a", "elevator", "radiology"])

        reroute = m.check_route_deviation(planned, "cafeteria", destination_id="radiology", accessible_only=True)
        self.assertTrue(reroute["deviated"])
        self.assertEqual(reroute["status"], "rerouted")
        self.assertEqual(reroute["plan"]["route"][0], "cafeteria")
        self.assertEqual(reroute["plan"]["route"][-1], "radiology")

        arrived = m.check_route_deviation(planned, "radiology", destination_id="radiology")
        self.assertFalse(arrived["deviated"])
        self.assertEqual(arrived["status"], "arrived")

    def test_serialization_roundtrip(self):
        m = self._build_sample_map()
        payload = m.to_dict()
        restored = IndoorMap.from_dict(payload)
        self.assertEqual(set(restored.locations.keys()), set(m.locations.keys()))
        self.assertEqual(restored.find_route("lobby", "radiology"), m.find_route("lobby", "radiology"))


if __name__ == "__main__":
    unittest.main()
