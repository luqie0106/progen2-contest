"""Self-contained competition entry; assets and device are supplied by evaluator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from load4_fp16_prefill.solution import Solution
