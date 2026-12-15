#!/usr/bin/env python3
"""Export exact committed source into new isolated directories, preserving existing working trees."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from research_window import W


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(source,commit,dest):
    commit=subprocess.check_output(['git','rev-parse',commit+'^{commit}'],cwd=source,text=True).strip()
    tree=subprocess.check_output(['git','rev-parse',commit+'^{tree}'],cwd=source,text=True).strip()
    dest.mkdir() # never merge into or overwrite an existing snapshot
    archive=dest/'TensorFold-source.tar'
    subprocess.run(['git','archive','--format=tar','--prefix=TensorFold/','--output='+str(archive),commit],cwd=source,check=True)
    with tarfile.open(archive)as tar:tar.extractall(dest,filter='data')
    files={str(p.relative_to(dest)):sha(p)for p in(dest/'TensorFold').rglob('*')if p.is_file()}
    record=dict(schema='strixfold-committed-source/1',commit=commit,tree=tree,archive_sha256=sha(archive),files=files,
        limits='Committed tracked source only. Existing local modifications, source checkouts, model files, caches and production links are untouched.')
    (dest/'SOURCE.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def remote_verify(relative,commit,archive_sha):
    return ('import hashlib,json;from pathlib import Path;p=Path.home()/'+repr(relative)+';'
        'r=json.loads((p/"SOURCE.json").read_text());assert r["commit"]=='+repr(commit)+';'
        'assert r["archive_sha256"]=='+repr(archive_sha)+';'
        'assert hashlib.sha256((p/"TensorFold-source.tar").read_bytes()).hexdigest()==r["archive_sha256"];'
        'assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in r["files"].items());'
        'print(json.dumps({"source_commit":r["commit"],"source_tree":r["tree"],"verified_files":len(r["files"]),"archive_sha256":r["archive_sha256"]}))')


def mirror_baseline(window,source):
    record=json.loads((W/'deploy/rdma-overlap-cadence/DEPLOY.json').read_text())
    commit=record['commit'];parent=W/'source-snapshots';parent.mkdir(exist_ok=True)
    dest=parent/commit
    if dest.exists():raise FileExistsError('Baseline snapshot already exists; verify it explicitly before reuse')
    relative='tfp/prefill-optimization/source-snapshots/'+commit
    check='from pathlib import Path;p=Path.home()/'+repr(relative)+';assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True)'
    window.run(['ssh','node0','python3 -c '+shlex.quote(check)],'baseline-source-new-destination',15)
    snapshot=create(source,commit,dest)
    window.run(['scp','-qr',str(dest),'node0:tfp/prefill-optimization/source-snapshots/'],'baseline-source-copy',45)
    window.run(['ssh','node0','python3 -c '+shlex.quote(remote_verify(relative,commit,snapshot['archive_sha256']))],
               'baseline-source-verify',30)
    return dict(commit=commit,source=str(dest/'TensorFold'),archive_sha256=snapshot['archive_sha256'],files=len(snapshot['files']),both_hosts_verified=True)
