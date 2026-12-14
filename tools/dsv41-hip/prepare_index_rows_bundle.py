#!/usr/bin/env python3
"""Package a clean, source-matched experimental build with its matching launcher. Never starts an engine."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

SOURCE = Path(__file__).resolve().parents[2]
W = Path.home() / 'tfp/prefill-optimization'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(SOURCE), *args], text=True).strip()


def native_source_digest():
    files = subprocess.check_output(['git', '-C', str(SOURCE), 'ls-files', '-z', '--',
                                     'zig', 'build.zig', 'build.zig.zon']).decode().split('\0')
    hashes = {name: sha(SOURCE / name) for name in files if name}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def prepare(receipt, mirror=False):
    if git('status', '--porcelain'):
        raise RuntimeError('Commit and preserve local changes before packaging')
    commit = git('rev-parse', 'HEAD')
    build = json.loads(receipt.read_text())
    if (build.get('returncode') != 0 or build.get('aborted') or build.get('step') != 'native-hip'
            or build.get('source_commit') != commit or build.get('source_sha256') != native_source_digest()
            or Path(build['worktree']).resolve() != SOURCE):
        raise RuntimeError('Build receipt does not describe this exact clean native source')
    name = 'dma-index-rows-' + commit[:12]
    destination = W / 'deploy' / name
    stage = W / 'experiments' / (name + '-bundle')
    if destination.exists() or stage.exists():
        raise FileExistsError('Preserve the existing bundle; do not overwrite it')
    stage.mkdir(parents=True)
    shutil.copytree(SOURCE / 'zig-out/native-hip', stage / 'native-hip')
    tools = SOURCE / 'tools/dsv41-hip'
    for source in tools.rglob('*'):
        relative = source.relative_to(tools)
        if (source.is_file() and source.suffix in ('.sh', '.py', '.conf')
                and not any(part in ('performance', 'evidence', '__pycache__') for part in relative.parts)):
            target = stage / 'tools/dsv41-hip' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    archive = stage / 'SOURCE.tar.gz'
    with archive.open('xb') as output:
        subprocess.run(['git', '-C', str(SOURCE), 'archive', '--format=tar.gz',
                        '--prefix=source/TensorFold/', commit], stdout=output, check=True)
    native = {str(p.relative_to(stage)): sha(p) for p in sorted((stage/'native-hip').rglob('*')) if p.is_file()}
    launcher = {str(p.relative_to(stage)): sha(p) for p in sorted((stage/'tools').rglob('*')) if p.is_file()}
    (stage/'NATIVE-SHA256.json').write_text(json.dumps(native, indent=2) + '\n')
    (stage/'TOOLS-SHA256.json').write_text(json.dumps(launcher, indent=2) + '\n')
    metadata = dict(schema='tf-port-deploy/1', commit=commit, bin_commit=commit, clean=True,
                    tree=git('rev-parse', 'HEAD^{tree}'), source_archive_sha256=sha(archive),
                    source_subdirectory='source/TensorFold', source_sha256=build['source_sha256'],
                    purpose='Unqualified opt-in index-row research; no production activation', qualified=False)
    (stage/'DEPLOY.json').write_text(json.dumps(metadata, indent=2) + '\n')
    shutil.copy2(receipt, stage/'BUILD-CHECKS.json')
    for manifest in (native, launcher):
        if any(sha(stage/name) != digest for name, digest in manifest.items()):
            raise RuntimeError('Bundle integrity changed while preparing it')
    if git('status', '--porcelain') or git('rev-parse', 'HEAD') != commit:
        raise RuntimeError('Source checkout changed while preparing the bundle')
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(destination)
    result = dict(name=name, commit=commit, directory=str(destination), native_files=len(native),
                  launcher_files=len(launcher), qualified=False, activated=False)
    if mirror:
        package = W / 'patches' / (name + '.tar.gz')
        with tarfile.open(package, 'x:gz') as tar:
            tar.add(destination, arcname=name)
        digest = sha(package)
        subprocess.run(['scp', '-q', str(package), 'node0:tfp/prefill-optimization/patches/'], check=True, timeout=90)
        program = '''import hashlib,json,tarfile,tempfile
from pathlib import Path
w=Path.home()/'tfp/prefill-optimization';name=NAME;p=w/'patches'/(name+'.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==DIGEST
target=w/'deploy'/name
assert not target.exists(),'Preserve existing bundle'
with tempfile.TemporaryDirectory(prefix='.index-bundle-',dir=w/'deploy')as directory:
 with tarfile.open(p)as tar:
  assert all((m.isdir()or m.isfile())and m.name.split('/')[0]==name and '..'not in Path(m.name).parts for m in tar.getmembers())
  tar.extractall(directory,filter='data')
 source=Path(directory)/name;meta=json.loads((source/'DEPLOY.json').read_text())
 assert meta['commit']==COMMIT and meta['qualified']is False
 for manifest in ('NATIVE-SHA256.json','TOOLS-SHA256.json'):
  assert all(hashlib.sha256((source/n).read_bytes()).hexdigest()==v for n,v in json.loads((source/manifest).read_text()).items())
 assert hashlib.sha256((source/'SOURCE.tar.gz').read_bytes()).hexdigest()==meta['source_archive_sha256']
 source.rename(target)
print(json.dumps(dict(commit=COMMIT,directory=str(target),verified=True,activated=False)))
'''
        for key, value in (('NAME', name), ('DIGEST', digest), ('COMMIT', commit)):
            program = program.replace(key, repr(value))
        process = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'python3', '-'], input=program,
                                 text=True, capture_output=True, check=True, timeout=60)
        result['remote'] = json.loads(process.stdout)
        result['package_sha256'] = digest
    (W/'results'/(name+'-bundle.json')).write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--mirror', action='store_true')
    arguments = parser.parse_args()
    print(json.dumps(prepare(arguments.receipt, arguments.mirror)))
