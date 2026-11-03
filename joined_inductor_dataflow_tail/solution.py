"""Current integrated Graph combination with the joined Inductor GEMM."""
from graph_dataflow_compiled_tail.solution import Solution as Integrated
from joined_gemm_inductor.solution import Solution as JoinedInductor


class Solution(Integrated, JoinedInductor):
    team_name = 'joined_inductor_dataflow_tail'

    @property
    def metadata(self):
        return dict(super().metadata, combination='joined-inductor-dataflow-tail')
