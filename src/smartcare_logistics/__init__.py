from pathlib import Path
import sys
from typing import Optional, Sequence

from smartcare_logistics.search import (
    GRAPH,
    LOCATIONS,
    C_MIN,
    HEURISTIC_S1,
    get_full_path_names,
    compute_admissible_heuristic,
    uniform_cost_search,
    a_star_search,
)
from smartcare_logistics.solver import (
    CSP,
    ac3,
    revise,
    backtracking_search,
    select_unassigned_variable_mrv,
    order_domain_values_lcv,
    forward_check,
    create_medical_fleet_csp,
    not_equal_constraint,
)

__all__ = [
    # Milestone 1: State-Space Search
    "GRAPH",
    "LOCATIONS",
    "C_MIN",
    "HEURISTIC_S1",
    "get_full_path_names",
    "compute_admissible_heuristic",
    "uniform_cost_search",
    "a_star_search",
    # Milestone 2: CSP Solver
    "CSP",
    "ac3",
    "revise",
    "backtracking_search",
    "select_unassigned_variable_mrv",
    "order_domain_values_lcv",
    "forward_check",
    "create_medical_fleet_csp",
    "not_equal_constraint",
    # CLI Entrypoint
    "main",
]


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entrypoint paket SmartCare Logistics untuk CLI script `smartcare-logistics`."""
    src_dir = str(Path(__file__).resolve().parent.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from main import main as cli_main

    cli_main(list(argv) if argv is not None else None)
