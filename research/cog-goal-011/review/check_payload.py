"""Decode the frozen script and compare every embedded source byte to the receipt."""
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

root=Path(__file__).resolve().parents[2]
launch=root/'cog_goal_011/launch'
build=json.loads((launch/'BUILD_RECEIPT.json').read_text())
previous=json.loads((root/'cog_agent_memory_008/launch/BUILD_RECEIPT.json').read_text())
metadata=json.loads((launch/'kernel-metadata.json').read_text())
assert metadata['is_private'] is True and metadata['enable_internet'] is False
assert metadata['enable_gpu'] and metadata['machine_shape']=='NvidiaTeslaT4'
assert metadata['docker_image']=='gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
assert metadata['model_sources']==metadata['dataset_sources']==metadata['competition_sources']==[]
assert metadata['kernel_sources']==['eweewee2/cog-agent-memory-006-60601']
assert build['provider_seconds']==2700 and build['conservative_gpu_seconds']==5400
assert sha256((launch/'run.py').read_bytes()).hexdigest()==build['run_sha256']
assert sha256((launch/'kernel-metadata.json').read_bytes()).hexdigest()==build['metadata_sha256']
tree=ast.parse((launch/'run.py').read_text())
vals={stmt.targets[0].id: stmt.value.value for stmt in tree.body if isinstance(stmt,ast.Assign) and
      isinstance(stmt.targets[0],ast.Name) and isinstance(stmt.value,ast.Constant)}
raw=base64.b64decode(vals['ARCHIVE_B64'],validate=True)
assert sha256(raw).hexdigest()==build['payload_sha256']==vals['ARCHIVE_SHA']
with ZipFile(BytesIO(raw)) as archive:
    assert archive.testzip() is None
    names=archive.namelist()
    assert len(names)==len(set(names))==21
    assert set(names)==set(build['source_files'])
    previous_names=[]
    for name in names:
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert Path(name).suffix in {'.py','.json','.md'}
        content=archive.read(name)
        assert sha256(content).hexdigest()==build['source_files'][name]
        assert content==(root/name).read_bytes()
        if name in previous['source_files']:
            assert build['source_files'][name]==previous['source_files'][name]
            previous_names.append(name)
    assert len(previous_names)==18
    assert set(names)-set(previous_names)=={'cog_goal_011/study.py','cog_goal_011/PROTOCOL.md','cog_goal_010/semantic_head/model.py'}
print(json.dumps(dict(private=True,internet=False,embedded_files=len(names),unchanged_prior_files=len(previous_names),
               run_sha256=build['run_sha256'],payload_sha256=build['payload_sha256'],metadata_sha256=build['metadata_sha256'])))
