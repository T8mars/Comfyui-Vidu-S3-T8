"""CUDA correctness tests for packed Mini layers and four-shard Pro projections."""
from pathlib import Path
import os, sys, torch
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,os.getenv("VIDU_CODE",str(R)))
from vidus3.engine.transformer.modules.compact import CompactLinear
from vidus3.engine.transformer.modules.quantized import Int8Linear, W4A8Linear, GroupedW4A8Linear
from vidus3.engine.transformer.triton_ops.int8 import int8_linear
from vidus3.engine.transformer.triton_ops.moe import dispatch
from vidus3.engine.placement import active, running, Policy

torch.manual_seed(1703)
for bits in [4,6]:
    for group in [64,128]:
        n,k=257,256
        base=Int8Linear(k,n,group_size=group)
        base.weight.random_(-127,128)
        base.weight[0].zero_()
        base.weight_scale.uniform_(0.001,0.07)
        original=base.weight.clone()
        b=CompactLinear(base,bits,"cuda",lambda:None).cuda()
        assert torch.equal(original,base.weight)
        assert b.weight.numel()*8==bits*n*k
        v=original.float().reshape(n,-1,group)
        factor=v.abs().amax(-1).clamp_min(1)/(2**(bits-1)-1)
        deq=(v.double()*(2**(bits-1)-1)/v.abs().amax(-1,keepdim=True).clamp_min(1)).round().to(torch.int8).reshape(n,k).cuda()
        torch.testing.assert_close(b.weight_scale,(base.weight_scale*factor).cuda(),atol=0,rtol=3e-7)
        scales=b.weight_scale
        for m in (0,25,129,3096):
            x=torch.randn(1,m,k,dtype=torch.bfloat16,device="cuda")
            ref=int8_linear(x,deq,scales)
            out=b(x)
            torch.testing.assert_close(out,ref,rtol=0,atol=0)
        print("W",bits,"G",group,"packed equals explicit quantization",flush=True)

for grouped in (False,True):
    for partition in ("column","row"):
        n,k=128,256
        def layer():
            return (GroupedW4A8Linear(4,k,n) if grouped else W4A8Linear(k,n)).cuda()
        obj=layer()
        obj.local_tp=partition
        obj.in_features=k if partition=="column" else 4*k
        for key in ("weight","group_scale","channel_scale","inv_smooth"):
            v=getattr(obj,key)
            if partition=="row" or key!="inv_smooth":
                v=v.repeat(4,*([1]*v.ndim))
                setattr(obj,key,v)
            if v.dtype==torch.uint8:
                v.random_(0,8 if key=="group_scale" else 255)
            else:
                v.uniform_(.02,.9)
        for rows in (5,43):
            x=torch.randn(rows,obj.in_features,dtype=torch.bfloat16,device="cuda")
            if grouped:
                route=dispatch(torch.randint(0,4,(rows,2),device="cuda"),4)
                fn=lambda:obj(x,route,gather=True)
            else:
                x=x.view(1,rows,-1)
                fn=lambda:obj(x)
            with running(Policy(mode="compat")):
                ref=fn()
            out=fn()
            torch.testing.assert_close(out,ref,rtol=0,atol=0)
        print("W4A8",grouped,partition,"identical",flush=True)
