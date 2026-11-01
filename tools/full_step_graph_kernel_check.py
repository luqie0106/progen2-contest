"""Real-HIP-only bit checks for the device-position RoPE adapter and its graph."""


def check(solution,out):
    import torch
    from qk_joint_rope.core import apply_joint
    from full_step_graph.kernel import apply_joint_position
    from mlp_native_common import write
    rows=[]
    with torch.inference_mode():
        for batch in (1,4,8):
            packed=torch.randn(batch,1,3*solution.width,device=solution.device,dtype=torch.float32)
            q,_,k=packed.split(solution.width,dim=-1)
            shape=(batch,1,solution.heads,solution.head_width)
            q,k=q.view(shape),k.view(shape)
            pos=torch.zeros((),device=solution.device,dtype=torch.long)
            apply_joint_position(q,k,solution.sin,solution.cos,pos)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual=apply_joint_position(q,k,solution.sin,solution.cos,pos)
            for position in (0,31,287,575,solution.max_len-1):
                pos.fill_(position)
                expected=apply_joint(q,k,(solution.sin,solution.cos),offset=position)
                eager=apply_joint_position(q,k,solution.sin,solution.cos,pos)
                graph.replay()
                for mode,outputs in (('eager',eager),('graph',actual)):
                    bitwise=all(torch.equal(a.view(torch.int32),b.view(torch.int32)) for a,b in zip(expected,outputs))
                    rows.append(dict(batch=batch,position=position,mode=mode,bitwise=bitwise))
                    write(out/'kernel-check.json',dict(status='RUNNING',cases=rows))
                    if not bitwise:
                        torch.save(dict(query=q,key=k,position=position,mode=mode,expected=expected,actual=outputs),out/'kernel-failure.pt')
                        raise ValueError(f'NUMERICAL_FAILURE: device-position joint RoPE differs B={batch} pos={position} mode={mode}')
    return dict(status='PASS',cases=rows,scope='RoPE adapter only; not full model bitwise proof')
