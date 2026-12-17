import heapq
from collections import deque
from typing import Dict, List, Tuple, Optional

# Definisi Graf Ruang Keadaan untuk Distribusi Pasokan Medis Wilayah Kabupaten Toba (Acuan T02/T05)
# Simpul (Nodes): Depot Pasar Balige (S0) dan 7 Fasilitas Kesehatan Tujuan Kab. Toba (S1 hingga S7)
# Busur (Edges): Graf tak berarah (undirected) dengan bobot jarak mobil Google Maps (17 Desember 2026) dalam km
GRAPH: Dict[str, Dict[str, float]] = {
    "S0": {"S1": 19.0, "S2": 2.7, "S3": 3.0, "S4": 5.0, "S5": 7.7, "S7": 45.0},
    "S1": {"S0": 19.0, "S5": 12.0, "S6": 1.9, "S7": 43.0},
    "S2": {"S0": 2.7, "S3": 1.1, "S4": 3.0},
    "S3": {"S0": 3.0, "S2": 1.1},
    "S4": {"S0": 5.0, "S2": 3.0},
    "S5": {"S0": 7.7, "S1": 12.0, "S6": 13.0, "S7": 38.0},
    "S6": {"S1": 1.9, "S5": 13.0},
    "S7": {"S0": 45.0, "S1": 43.0, "S5": 38.0},
}

# Pemetaan kode state ke nama fasilitas kesehatan dan lokasi resmi Kabupaten Toba
LOCATIONS: Dict[str, str] = {
    "S0": "S0 - Pasar Balige (Depot Simulasi)",
    "S1": "S1 - RSUD Porsea",
    "S2": "S2 - RSU HKBP Balige",
    "S3": "S3 - Puskesmas Tandang Buhit",
    "S4": "S4 - Puskesmas Soposurung",
    "S5": "S5 - Puskesmas Laguboti",
    "S6": "S6 - Puskesmas Porsea",
    "S7": "S7 - Puskesmas Parsoburan",
}

# Bobot edge terkecil pada seluruh graf Kab. Toba: S2 (RSU HKBP Balige) <-> S3 (PKM Tandang Buhit) = 1.10 km
C_MIN: float = 1.10

# Fungsi Heuristik Default h(n) untuk Goal Utama Rumah Sakit Demo S1 (RSUD Porsea)
# Formula: h(n) = d_hop(n, S1) * C_MIN (di mana C_MIN = 1.10 km)
# Terbukti Admissible: h(n) <= h*(n) untuk seluruh simpul n
HEURISTIC_S1: Dict[str, float] = {
    "S0": 1.10,  # hop minimum = 1 -> 1 * 1.10
    "S1": 0.00,  # hop minimum = 0 -> 0 * 1.10
    "S2": 2.20,  # hop minimum = 2 -> 2 * 1.10
    "S3": 2.20,  # hop minimum = 2 -> 2 * 1.10
    "S4": 2.20,  # hop minimum = 2 -> 2 * 1.10
    "S5": 1.10,  # hop minimum = 1 -> 1 * 1.10
    "S6": 1.10,  # hop minimum = 1 -> 1 * 1.10
    "S7": 1.10,  # hop minimum = 1 -> 1 * 1.10
}


def get_full_path_names(path: Optional[List[str]]) -> str:
    """Fungsi pembantu untuk memformat daftar urutan state menjadi string nama fasilitas lengkap."""
    if not path:
        return "Tidak Ada Rute"
    return " -> ".join([LOCATIONS.get(node, node) for node in path])


def compute_admissible_heuristic(
    graph: Dict[str, Dict[str, float]], 
    goal: str, 
    c_min: float = C_MIN
) -> Dict[str, float]:
    """
    Menghitung kamus nilai heuristik admissible untuk sembarang node goal menggunakan jarak hop BFS:
    h(n) = min_hops(n, goal) * c_min.
    Dijamin admissible karena c_min adalah batas bawah biaya edge pada graf.
    """
    heuristic: Dict[str, float] = {}
    if goal not in graph:
        return {node: 0.0 for node in graph}

    # BFS untuk menghitung jumlah hop minimum dari goal ke seluruh node
    queue: deque = deque([(goal, 0)])
    visited_hops: Dict[str, int] = {goal: 0}

    while queue:
        current, hops = queue.popleft()
        for neighbor in graph.get(current, {}):
            if neighbor not in visited_hops:
                visited_hops[neighbor] = hops + 1
                queue.append((neighbor, hops + 1))

    for node in graph:
        hops = visited_hops.get(node, 0)
        heuristic[node] = round(hops * c_min, 2)

    return heuristic


def uniform_cost_search(
    graph: Dict[str, Dict[str, float]], 
    start: str, 
    goal: str
) -> Tuple[Optional[List[str]], float, int]:
    """
    Algoritma Uniform Cost Search (UCS) berbasis priority queue (heapq).
    Mengembalikan tuple (optimal_path, total_cost_km, nodes_explored).
    Uji tujuan (goal test) dilakukan saat node di-pop dari queue.
    """
    if start not in graph or goal not in graph:
        return None, float("inf"), 0

    pq: List[Tuple[float, str, List[str]]] = [(0.0, start, [start])]
    visited: Dict[str, float] = {}
    nodes_explored = 0

    while pq:
        cost, current, path = heapq.heappop(pq)

        if current in visited and visited[current] <= cost:
            continue
        visited[current] = cost
        nodes_explored += 1

        if current == goal:
            return path, cost, nodes_explored

        for neighbor, edge_cost in graph.get(current, {}).items():
            new_cost = cost + edge_cost
            if neighbor not in visited or new_cost < visited[neighbor]:
                heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))

    return None, float("inf"), nodes_explored


def a_star_search(
    graph: Dict[str, Dict[str, float]], 
    start: str, 
    goal: str, 
    heuristic: Optional[Dict[str, float]] = None
) -> Tuple[Optional[List[str]], float, int]:
    """
    Algoritma A* Search berbasis priority queue (heapq) yang dipandu fungsi heuristik admissible.
    Mengembalikan tuple (optimal_path, total_cost_km, nodes_explored).
    Uji tujuan (goal test) dilakukan saat node di-pop dari queue.
    """
    if start not in graph or goal not in graph:
        return None, float("inf"), 0

    if heuristic is None:
        heuristic = compute_admissible_heuristic(graph, goal)

    initial_h = heuristic.get(start, 0.0)
    # Format Tuple Priority Queue: (f_score, g_score, current, path)
    pq: List[Tuple[float, float, str, List[str]]] = [(initial_h, 0.0, start, [start])]
    visited: Dict[str, float] = {}
    nodes_explored = 0

    while pq:
        f_score, g_score, current, path = heapq.heappop(pq)

        if current in visited and visited[current] <= g_score:
            continue
        visited[current] = g_score
        nodes_explored += 1

        if current == goal:
            return path, g_score, nodes_explored

        for neighbor, edge_cost in graph.get(current, {}).items():
            new_g = g_score + edge_cost
            new_h = heuristic.get(neighbor, 0.0)
            new_f = new_g + new_h

            if neighbor not in visited or new_g < visited[neighbor]:
                heapq.heappush(pq, (new_f, new_g, neighbor, path + [neighbor]))

    return None, float("inf"), nodes_explored
