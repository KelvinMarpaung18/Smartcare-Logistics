"""
SmartCare Logistics - Milestone 5 Entrypoint (`python app.py` / `uv run python app.py`).

Meluncurkan antarmuka web interaktif Gradio yang mengintegrasikan seluruh subsistem:
- Milestone 1: State-Space Search (UCS & A* Search)
- Milestone 2: Constraint Satisfaction Problem Fleet Solver (AC-3 + MRV/LCV/FC)
- Milestone 3: Enterprise Vector Knowledge Base (ChromaDB + BM25 Hybrid Search)
- Milestone 4: ReAct Agent Loop + FastMCP Server (6 MCP Tools) + Grounded Generation.
"""

from pathlib import Path
import sys
from typing import Optional, Sequence

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from smartcare_logistics.web_ui import main as web_main


def main(argv: Optional[Sequence[str]] = None) -> int:
    return web_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
