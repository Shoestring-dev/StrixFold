#!/usr/bin/env python3
"""Package the already GPU-validated register rename in a new immutable research kit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from bank_layout_patch import NAME
from bank_kernel_trial import metadata
from dma_research import identity
from research_window import W


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--label', default='dma-gu-bank-v1')
    a = p.parse_args()
    if not a.label.replace('-', '').isalnum():
        raise ValueError('Literal new bundle label required')
    commit = identity()
    source = W/'deploy/rdma-overlap-cadence'
    proof_dir = W/'research/wmma-real-kernel-v1'
    proof = json.loads((proof_dir/'proof.json').read_text())
    candidate = proof_dir/'candidate.hsaco'
    if sha(candidate) != proof['candidate_sha256'] or not proof['baseline_roundtrip_text_exact']:
        raise RuntimeError('Frozen assembly proof changed')
    checks = [json.loads(p.read_text()) for p in (W/'results').glob('dma-bank-*-*.json')]
    for host in ('andromeda', 'vivian'):
        rows = [r for c in checks if c.get('host') == host and c.get('proof') == str(proof_dir/'proof.json')
                for r in c['records'] if r.get('kind') == 'correctness']
        if len(rows) < 10 or not all(r['exact'] and r['guards'] for r in rows):
            raise RuntimeError('Missing GPU correctness proof on ' + host)
    dest = W/'deploy'/a.label
    if dest.exists():
        raise FileExistsError('Never modify an existing bundle')
    old_kit = source/'native-hip/share/tensorfold/hip/gfx1151/dsv41'
    manifest = json.loads((old_kit/'manifest.json').read_text())
    obj = next(o for o in manifest['objects'] if o['origin'] == 'exl3_pf.hip')
    original = old_kit/obj['file']
    if sha(original) != proof['original_object_sha256'] or sha(original) != obj['sha256']:
        raise RuntimeError('Original object does not match the GPU proof')
    actual = {k['.name']: k for k in metadata(candidate)['amdhsa.kernels']}
    for kernel in metadata(original)['amdhsa.kernels']:
        want = dict(kernel)
        if want['.name'] == NAME:
            want['.vgpr_count'] = 256
        if actual.pop(want['.name']) != want:
            raise RuntimeError('Unexpected ABI/resource metadata change')
    if actual:
        raise RuntimeError('Unexpected added kernel')
    # Copies only: all deployed originals stay immutable, including their ELF containers.
    shutil.copytree(source, dest)
    kit = dest/'native-hip/share/tensorfold/hip/gfx1151/dsv41'
    old_name = obj['file']
    new_name = 'objects/' + sha(candidate) + '.hsaco'
    shutil.copyfile(candidate, kit/new_name)
    obj.update(file=new_name, sha256=sha(candidate), bytes=candidate.stat().st_size,
               owner=obj['owner']+'; checked physical register rename')
    for kernel in manifest['kernels']:
        if kernel['object'] == old_name:
            kernel['object'] = new_name
        if kernel['symbol'] == NAME:
            kernel['vgpr'] = 256
    (kit/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    record = json.loads((dest/'DEPLOY.json').read_text())
    record.update(purpose='isolated checked GU64k6 register rename; native binary unchanged',
                  controller_commit=commit, experimental_kit=True,
                  kit_patch=dict(proof=proof, baseline_bundle=str(source)))
    (dest/'DEPLOY.json').write_text(json.dumps(record, indent=2)+'\n')
    native = {str(p.relative_to(dest)): sha(p) for p in (dest/'native-hip').rglob('*') if p.is_file()}
    (dest/'NATIVE-SHA256.json').write_text(json.dumps(native, indent=2)+'\n')
    subprocess.run(['scp', '-qr', str(dest), 'node0:tfp/prefill-optimization/deploy/'], check=True, timeout=90)
    check = ('import hashlib,json;from pathlib import Path;p=Path.home()/"tfp/prefill-optimization/deploy"/'
             + repr(a.label) + ';d=json.loads((p/"NATIVE-SHA256.json").read_text());'
             'assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in d.items());print("immutable native hash verification passed")')
    subprocess.run(['ssh', 'node0', 'python3 -c '+__import__('shlex').quote(check)], check=True, timeout=45)
    print(json.dumps(dict(bundle=a.label, native_binary_commit=record['bin_commit'], controller_commit=commit,
                          candidate_sha256=sha(candidate), experimental_kit=True)))


if __name__ == '__main__':
    main()
