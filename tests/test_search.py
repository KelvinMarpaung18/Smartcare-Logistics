import sys
import os

# Tambahkan direktori src ke sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from smartcare_logistics.search import (
    C_MIN,
    GRAPH,
    HEURISTIC_S1,
    LOCATIONS,
    compute_admissible_heuristic,
    uniform_cost_search,
    a_star_search,
)


def test_main_scenario_s0_to_s1_rsud_porsea():
    """Memverifikasi skenario utama rumah sakit Toba: Pasar Balige (S0) -> RSUD Porsea (S1) = 19.00 km."""
    ucs_path, ucs_cost, ucs_explored = uniform_cost_search(GRAPH, "S0", "S1")
    astar_path, astar_cost, astar_explored = a_star_search(GRAPH, "S0", "S1", HEURISTIC_S1)

    assert ucs_path == ["S0", "S1"]
    assert round(ucs_cost, 2) == 19.00
    assert astar_path == ["S0", "S1"]
    assert round(astar_cost, 2) == 19.00
    assert astar_explored <= ucs_explored


def test_all_seven_toba_destinations_ucs_vs_astar():
    """Memverifikasi UCS dan A* menemukan biaya optimal identik untuk seluruh 7 tujuan Kabupaten Toba."""
    expected_routes = {
        "S1": (["S0", "S1"], 19.00),          # RSUD Porsea
        "S2": (["S0", "S2"], 2.70),           # RSU HKBP Balige
        "S3": (["S0", "S3"], 3.00),           # Puskesmas Tandang Buhit
        "S4": (["S0", "S4"], 5.00),           # Puskesmas Soposurung
        "S5": (["S0", "S5"], 7.70),           # Puskesmas Laguboti
        "S6": (["S0", "S5", "S6"], 20.70),    # Puskesmas Porsea via Laguboti
        "S7": (["S0", "S7"], 45.00),          # Puskesmas Parsoburan
    }
    assert len(GRAPH) == 8
    assert set(LOCATIONS.keys()) == {"S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"}
    assert C_MIN == 1.10

    for goal, (exp_path, exp_cost) in expected_routes.items():
        ucs_path, ucs_cost, ucs_explored = uniform_cost_search(GRAPH, "S0", goal)
        h = compute_admissible_heuristic(GRAPH, goal)
        astar_path, astar_cost, astar_explored = a_star_search(GRAPH, "S0", goal, h)

        assert ucs_path == exp_path
        assert astar_path == exp_path
        assert round(ucs_cost, 2) == exp_cost
        assert round(astar_cost, 2) == exp_cost
        assert astar_explored <= ucs_explored


def test_heuristic_admissibility_proof_all_toba_goals():
    """Membuktikan h(n) <= h*(n) untuk seluruh simpul n dan seluruh 7 tujuan Kabupaten Toba."""
    for goal in ("S1", "S2", "S3", "S4", "S5", "S6", "S7"):
        heuristic = compute_admissible_heuristic(GRAPH, goal)
        for node in GRAPH:
            _, true_cost, _ = uniform_cost_search(GRAPH, node, goal)
            h_val = heuristic[node]
            assert h_val <= true_cost + 1e-9, (
                f"Heuristik terlalu tinggi pada {node} -> {goal}: {h_val} > {true_cost}"
            )


def test_dynamic_heuristic_generator():
    """Memverifikasi generator compute_admissible_heuristic untuk S1 cocok dengan HEURISTIC_S1."""
    heuristic_s1_calc = compute_admissible_heuristic(GRAPH, "S1")
    for node in GRAPH:
        assert heuristic_s1_calc[node] == HEURISTIC_S1[node]


def test_edge_case_unreachable_node():
    """Memverifikasi algoritma mampu menangani simpul yang terisolasi/tidak terhubung."""
    disconnected_graph = {
        "Node_A": {"Node_B": 10.0},
        "Node_B": {"Node_A": 10.0},
        "Isolated_Node": {}
    }
    path, cost, explored = uniform_cost_search(disconnected_graph, "Node_A", "Isolated_Node")
    assert path is None
    assert cost == float("inf")


def test_edge_case_start_equals_goal():
    """Memverifikasi algoritma mengembalikan biaya 0 ketika simpul awal sama dengan simpul tujuan."""
    path, cost, explored = uniform_cost_search(GRAPH, "S0", "S0")
    assert path == ["S0"]
    assert cost == 0.0
    assert explored == 1