"""One-factor Decode experiments; inherited prefill and Graph lifecycle."""
import ast
import inspect
import os
import textwrap
from full_step_graph.solution import Solution as Integrated
VARIANTS=('control','no_expanded','no_joint','no_native_mlp','no_grouped_qkv','no_custom_gelu','revive_double_add')

def make_step(variant):
    source=textwrap.dedent(inspect.getsource(Integrated._step))
    replacements={
      'no_grouped_qkv':('qkv = block.attn.qkv_proj(x)\n        q,v,k = qkv.split(self.width,dim=-1)',
                        'qkv = self._original_qkv[layer](x)\n        q,v,k = self._split_original(qkv)'),
      'revive_double_add':('h = out + block._mlp_decode(x) + h',
                          "h = self._double_add(out, block._mlp_decode(x), h, variant='nan-right')[0]")}
    if variant in replacements:
        old,new=replacements[variant]
        if source.count(old)!=1:raise ValueError('Frozen step source changed')
        source=source.replace(old,new)
    namespace=dict(Integrated._step.__globals__)
    exec(compile(ast.parse(source),'<graph-ablation-step>','exec'),namespace)
    return namespace['_step']

class Solution(Integrated):
    team_name='graph_ablation_revival'
    def __init__(self,*args,**kwargs):
        self.variant=os.environ.get('PROGEN_GRAPH_VARIANT','control')
        if self.variant not in VARIANTS:raise ValueError('Unknown Graph variant')
        super().__init__(*args,**kwargs)
        import torch
        from types import MethodType
        from mlp_block_dispatch.core import bind_mlp
        from qkv_grouped.core import group_perm
        self._original_qkv=[]
        for b in self.blocks:
            w=b.attn.qkv_proj.weight
            inverse=group_perm(self.heads,self.head_width).argsort().to(w.device)
            linear=torch.nn.Linear(self.width,3*self.width,bias=False,device=w.device,dtype=w.dtype).eval()
            with torch.no_grad():linear.weight.copy_(w.index_select(0,inverse))
            if not torch.equal(linear.weight.index_select(0,group_perm(self.heads,self.head_width).to(w.device)).view(torch.int32),w.view(torch.int32)):
                raise ValueError('NUMERICAL_FAILURE: restored QKV weight mapping')
            linear.requires_grad_(False);self._original_qkv.append(linear)
        if self.variant=='no_expanded':
            from graph_ablation.kernel import compact
            self.sin=self.sin[:,::2].contiguous();self.cos=self.cos[:,::2].contiguous()
            self._rope=compact
        elif self.variant=='no_joint':
            from graph_ablation.kernel import separate
            self._rope=separate
        elif self.variant=='no_native_mlp':
            for b in self.blocks:b._mlp_decode=bind_mlp(b.mlp,None,'B')
        elif self.variant=='no_custom_gelu':
            from transformers.activations import NewGELUActivation
            from mlp_fusion.gelu import validate_activation
            validate_activation(NewGELUActivation())
            for b in self.blocks:
                cells=dict(zip(b._mlp_decode.__code__.co_freevars,(c.cell_contents for c in b._mlp_decode.__closure__)))
                b._mlp_decode=self._bind(cells['fc_in'],NewGELUActivation().eval(),cells['fc_out'],cells['dropout'])
        elif self.variant=='revive_double_add':
            from graph_ablation.residual import launch
            self._double_add=launch
        self._step=MethodType(make_step(self.variant),self)

    def _capture(self):
        try:return super()._capture()
        except Exception as exc:raise RuntimeError('GRAPH_CAPTURE_FAILURE: '+str(exc)) from exc

    @staticmethod
    def _bind(fc_in,act,fc_out,dropout):
        def decode(x):return dropout(fc_out(act(fc_in(x))))
        return decode

    def _split_original(self,qkv):
        q,v,k=qkv.reshape(*qkv.shape[:-1],8,-1).split(self.width//8,dim=-1)
        shape=(*qkv.shape[:-1],self.heads,self.head_width)
        return q.reshape(shape),v.reshape(shape),k.reshape(shape)

    @property
    def metadata(self):
        return dict(super().metadata,graph_experiment_variant=self.variant,
          experiment_scope='decode-only; frozen integrated prefill',
          decode_native_mlp=self.variant!='no_native_mlp',decode_custom_gelu=self.variant!='no_custom_gelu',
          decode_grouped_qkv=self.variant!='no_grouped_qkv',decode_joint_rope=self.variant!='no_joint',
          decode_expanded_tables=self.variant!='no_expanded')
