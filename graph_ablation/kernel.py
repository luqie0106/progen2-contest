"""Device-position adapters with unchanged arithmetic and launch flags."""
import torch
import triton
import triton.language as tl
from attention_rope_layout.kernel import _rotary_kernel
from graph_ablation.compact_kernel import _compact_rotary_kernel
OPTIONS=dict(num_warps=4,num_stages=1,enable_fp_fusion=False,allow_flush_denorm=False,reorder_instr=0)

@triton.jit
def _single(X,SIN,COS,OUT,POSITION,
 B:tl.constexpr,S:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
 SS:tl.constexpr,SR:tl.constexpr,CS:tl.constexpr,CR:tl.constexpr,
 BATCH:tl.constexpr,HEADS:tl.constexpr,WIDTH:tl.constexpr,ROTARY:tl.constexpr,BLOCK:tl.constexpr):
    _rotary_kernel(X,SIN,COS,OUT,B,S,H,W,SS,SR,CS,CR,
                  BATCH,1,HEADS,ROTARY,WIDTH,tl.load(POSITION),BLOCK)

@triton.jit
def _compact(K,Q,SIN,COS,OK,OQ,POSITION,
 KB:tl.constexpr,KS:tl.constexpr,KH:tl.constexpr,KW:tl.constexpr,
 QB:tl.constexpr,QS:tl.constexpr,QH:tl.constexpr,QW:tl.constexpr,
 SS:tl.constexpr,SR:tl.constexpr,CS:tl.constexpr,CR:tl.constexpr,
 BATCH:tl.constexpr,HEADS:tl.constexpr,WIDTH:tl.constexpr,ROTARY:tl.constexpr,BLOCK:tl.constexpr):
    offset=tl.load(POSITION)
    if tl.program_id(1)==0:
        _compact_rotary_kernel(K,SIN,COS,OK,KB,KS,KH,KW,SS,SR,CS,CR,
                              BATCH,1,HEADS,ROTARY,WIDTH,offset,BLOCK)
    else:
        _compact_rotary_kernel(Q,SIN,COS,OQ,QB,QS,QH,QW,SS,SR,CS,CR,
                              BATCH,1,HEADS,ROTARY,WIDTH,offset,BLOCK)

def separate(query,key,sin,cos,position):
    ok=torch.empty(key.shape,dtype=key.dtype,device=key.device)
    oq=torch.empty(query.shape,dtype=query.dtype,device=query.device)
    for x,out in ((key,ok),(query,oq)):
        _single[(triton.cdiv(x.numel(),256),)](x,sin,cos,out,position,*x.stride(),
          *sin.stride(),*cos.stride(),x.shape[0],x.shape[2],x.shape[3],sin.shape[1],256,**OPTIONS)
    return oq,ok

def compact(query,key,sin,cos,position):
    ok=torch.empty(key.shape,dtype=key.dtype,device=key.device)
    oq=torch.empty(query.shape,dtype=query.dtype,device=query.device)
    _compact[(triton.cdiv(key.numel(),256),2)](key,query,sin,cos,ok,oq,position,
      *key.stride(),*query.stride(),*sin.stride(),*cos.stride(),key.shape[0],
      key.shape[2],key.shape[3],sin.shape[1]*2,256,**OPTIONS)
    return oq,ok
