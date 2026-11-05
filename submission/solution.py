"""Self-contained competition entry; assets and device are supplied by evaluator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from load3_w2.solution import Solution
