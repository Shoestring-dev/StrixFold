"""Interval unions and classification shared by the profiling analyzers."""
def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:
            continue
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:
            out.append((a,b))
    return out


def duration(intervals):
    return sum(b-a for a,b in merge(intervals))/1e9


def intersection(a,b):
    a,b=merge(a),merge(b)
    out=[]
    i=j=0
    while i<len(a) and j<len(b):
        lo,hi=max(a[i][0],b[j][0]),min(a[i][1],b[j][1])
        if lo<hi:
            out.append((lo,hi))
        if a[i][1]<b[j][1]:
            i+=1
        else:
            j+=1
    return out


def complement(intervals,start,end):
    out=[]
    at=start
    for a,b in merge(intervals):
        a,b=max(a,start),min(b,end)
        if b<=a:
            continue
        if a>at:
            out.append((at,a))
        at=max(at,b)
    if at<end:
        out.append((at,end))
    return out


def category(name):
    if 'pf_experts_gu' in name:return 'expert_gate_up'
    if 'pf_experts_down' in name:return 'expert_down'
    if 'pf_experts_' in name:return 'expert_prepare_combine'
    if 'exl3_gemm' in name:return 'dense_exl3_gemm'
    if '_hc_' in name:return 'hyperconnection_mix'
    if 'coll_stage' in name:return 'collective_stage'
    if 'coll_collect' in name:return 'collective_consume_including_wait'
    if any(s in name for s in ('index','topk','candidate','_candidates')):return 'indexer_selection'
    if any(s in name for s in ('attn','rope','fp4','compress')):return 'attention_and_kv'
    if 'copyBuffer' in name:return 'copy_kernels'
    return 'other_kernels'


