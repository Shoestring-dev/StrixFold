#!/usr/bin/env python3
"""Generate an isolated, invertible physical-register rename; never edit a deployed code object."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

NAME='tf_ds_exl3_pf_experts_gu64_k6'
CUTS=(136,136,136,159,187)
TOKEN=re.compile(r'\bv\[(\d+):(\d+)\]|\bv(\d+)\b')


def reg(n):return n+sum(n>=cut for cut in CUTS)


def rename(match):
    a,b,c=match.groups()
    if c is not None:return 'v'+str(reg(int(c)))
    a,b=int(a),int(b)
    if reg(b)-reg(a)!=b-a:raise RuntimeError('Register tuple crosses a rename gap')
    return f'v[{reg(a)}:{reg(b)}]'


def generate(text):
    start=text.index('\n'+NAME+':')+1
    end=text.index('.Lfunc_end',start)
    before=text[start:end]
    out=[];splits=[]
    for line in before.splitlines(keepends=True):
        instruction,sep,comment=line.partition(';')
        changed=TOKEN.sub(rename,instruction)
        if 'v_dual_' in changed:
            ops=changed.strip().split(' :: ')
            if len(ops)!=2:raise RuntimeError('Unexpected VOPD syntax')
            destinations=[re.match(r'v_dual_\w+\s+v(\d+)',op)for op in ops]
            if any(m is None for m in destinations):raise RuntimeError('Unexpected VOPD destination')
            invalid = int(destinations[0][1])%2==int(destinations[1][1])%2
            original_ops=instruction.strip().split(' :: ')
            source_operands=[[op.split(None,1)[1].split(',')[1:] for op in packet] for packet in (original_ops,ops)]
            # Preserve source-bank/parity constraints, including gfx11 forwarding interlocks.
            for source_index in range(min(map(len,source_operands[1]))):
                old_regs=[re.search(r'\bv(\d+)\b',side[source_index])for side in source_operands[0]]
                new_regs=[re.search(r'\bv(\d+)\b',side[source_index])for side in source_operands[1]]
                if all(old_regs) and all(new_regs):
                    old_banks=[int(m[1])for m in old_regs];new_banks=[int(m[1])for m in new_regs]
                    invalid |= any(old_banks[0]%banks!=old_banks[1]%banks and new_banks[0]%banks==new_banks[1]%banks for banks in (2,4))
            if invalid:
                allowed={'mov_b32','and_b32','add_f32','fmac_f32','cndmask_b32','mul_f32','lshlrev_b32','sub_f32','min_f32','add_nc_u32'}
                names=[op.split()[0].removeprefix('v_dual_')for op in ops]
                if any(name not in allowed for name in names):
                    raise RuntimeError('Unsupported dual opcode')
                values=[list(map(int,re.findall(r'\bv(\d+)\b',op)))for op in ops]
                hazards=[values[0][0] in values[1][1:],values[1][0] in values[0][1:]]
                if all(hazards):raise RuntimeError('Cyclic VOPD read-before-write dependence')
                sequence=(1,0) if hazards[0] else (0,1)
                changed=''.join('\t'+ops[i].replace('v_dual_'+names[i],'v_'+names[i]+'_e32')+'\n'for i in sequence)
                splits.append(dict(original=instruction.strip(),replacement=changed.strip()))
        out.append(changed+(sep+comment if sep else ''))
    if not splits:raise RuntimeError('Expected at least one VOPD split')
    result=text[:start]+''.join(out)+text[end:]
    # Both descriptor, symbolic compiler resource value and YAML metadata must agree.
    descriptor=result.index('.amdhsa_kernel '+NAME)
    descriptor_end=result.index('.end_amdhsa_kernel',descriptor)
    old=result[descriptor:descriptor_end]
    assert old.count('.amdhsa_next_free_vgpr 251')==1
    result=result[:descriptor]+old.replace('.amdhsa_next_free_vgpr 251','.amdhsa_next_free_vgpr 256')+result[descriptor_end:]
    old=f'.L{NAME}.num_vgpr, 251';assert result.count(old)==1
    result=result.replace(old,f'.L{NAME}.num_vgpr, 256')
    metadata=re.search(r'    \.name:\s+'+NAME+r'\n(?P<tail>.*?    \.vgpr_count:\s+)251(?=\n)',result,re.S)
    if not metadata:raise RuntimeError('Missing exact kernel metadata')
    at=metadata.end()-3
    result=result[:at]+'256'+result[at+3:]
    # The map is injective and every original explicit VGPR can be recovered.
    mapping={i:reg(i)for i in range(251)}
    assert len(set(mapping.values()))==251 and max(mapping.values())==255
    operands=lambda line:[int(a or c)for a,b,c in TOKEN.findall(line.split(';',1)[0])]
    wmma=[line for line in before.splitlines()if 'v_wmma_f32_16x16x16_f16'in line]
    distinct=sum(len({reg(v)%4 for v in operands(line)[:3]})==3 for line in wmma)
    return result,dict(kernel=NAME,cuts=CUTS,original_vgprs=251,renamed_vgprs=256,
        hardware_allocation_vgprs=256,static_wmma=len(wmma),distinct_operand_banks=distinct,
        split_vopd=splits,register_map=mapping,
        limits='Exact global rename and independent move split preserve instruction arithmetic/order; assembler validity and exact GPU outputs remain mandatory. Static WMMA counts do not establish performance.')


def elf_sections(path):
    body=Path(path).read_bytes()
    h=struct.unpack_from('<16sHHIQQQIHHHHHH',body)
    assert h[0][:6]==b'\x7fELF\x02\x01'
    headers=[struct.unpack_from('<IIQQQQIIQQ',body,h[6]+i*h[11])for i in range(h[12])]
    st=headers[h[13]];names=body[st[4]:st[4]+st[5]]
    return {names[s[0]:].split(b'\0',1)[0].decode():body[s[4]:s[4]+s[5]]for s in headers if s[1]!=8}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if a.output.exists()or not a.output.parent.is_dir():raise RuntimeError('Use a new isolated output file')
    old=a.input.read_text();new,report=generate(old)
    a.output.write_text(new)
    report.update(input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest())
    a.output.with_suffix('.proof.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items()if k not in ('register_map','split_vopd')}))
