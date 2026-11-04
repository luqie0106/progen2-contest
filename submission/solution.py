"""Self-contained competition entry; assets and device are supplied by evaluator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from w16a32_load1_graph.solution import Solution
