"""Same fixed-capacity step as Graph, submitted eagerly for causal ablation."""
from full_step_graph.solution import Solution as GraphSolution


class Solution(GraphSolution):
    team_name = 'full_step_static_eager_control'
    decode_mode = 'eager'
