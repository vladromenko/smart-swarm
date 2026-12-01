"""Historical ACT preparation preserves native geometry, normalization and chunk repair."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from smart_swarm.native_act_profile import inspect, load_policy
from smart_swarm.episode import sha


def checkpoint(tmp_path):
    folder = tmp_path/'pretrained_model'
    folder.mkdir()
    config = {'type':'act','input_features':{'observation.state':{'type':'STATE','shape':[6]},
        'observation.images.wrist':{'type':'VISUAL','shape':[3,256,256]}},
        'output_features':{'action':{'type':'ACTION','shape':[6]}},
        'chunk_size':50,'n_action_steps':50,'temporal_ensemble_coeff':None}
    files = {'config.json':config,'object_adapter.json':{'mode':'rgb_state'},
        'policy_preprocessor.json':{'steps':[
            {'registry_name':'so101_centered_letterbox_processor','config':{'height':256,'width':256}},
            {'registry_name':'normalizer_processor','state_file':'pre.safetensors'}]},
        'policy_postprocessor.json':{'steps':[
            {'registry_name':'unnormalizer_processor','state_file':'post.safetensors'}]}}
    for name,value in files.items():
        (folder/name).write_text(json.dumps(value))
    for name in ('model.safetensors','pre.safetensors','post.safetensors'):
        (folder/name).write_bytes(b'fixture only, never loaded')
    manifest = {'status':'complete','technical_test':False,'step':30000,
        'model_sha256':sha(folder/'model.safetensors'),
        'files_sha256':{path.name:sha(path) for path in folder.iterdir()}}
    (tmp_path/'checkpoint.json').write_text(json.dumps(manifest))
    return folder


def test_original_profile_preserved(tmp_path):
    profile = inspect(checkpoint(tmp_path))
    assert profile['cameras']==['observation.images.wrist']
    assert profile['chunk_size']==50 and profile['reader_resize'] is False
    assert profile['normalization_source']=='initial native checkpoint processors'
    assert 'pre.safetensors' in profile['files']


@pytest.mark.parametrize('field,value',[
    ('n_action_steps',1),('temporal_ensemble_coeff',-.5),('chunk_size',24)])
def test_prior_broken_execution_profile_not_silently_adapted(tmp_path,field,value):
    folder = checkpoint(tmp_path)
    path = folder/'config.json'
    value_config = json.loads(path.read_text())
    value_config[field] = value
    path.write_text(json.dumps(value_config))
    with pytest.raises(ValueError,match='repaired 50-step'):
        inspect(folder)


def test_changed_normalizer_rejected(tmp_path):
    folder = checkpoint(tmp_path)
    (folder/'pre.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError,match='integrity manifest'):
        inspect(folder)


def test_loading_delegates_to_native_integrity_and_resource_checks(tmp_path,monkeypatch):
    folder = checkpoint(tmp_path)
    calls = []
    policy = SimpleNamespace(float=lambda:'original-policy')
    def native(path,**options):
        calls.append((path,options))
        return SimpleNamespace(policy=policy,preprocessor='original-pre',postprocessor='original-post')
    monkeypatch.setitem(sys.modules,'so101_lab.inference',SimpleNamespace(load_checkpoint=native))
    assert load_policy(folder)==('original-policy','original-pre','original-post')
    assert calls==[(folder,{'device':'cpu'})]


def test_training_reader_retains_raw_geometry_for_native_processor(monkeypatch):
    torch = pytest.importorskip('torch')
    from smart_swarm.physical_training import NativeTrainingData
    from smart_swarm.physical_motor_dataset import PhysicalMotorDataset
    monkeypatch.setattr(PhysicalMotorDataset,'__init__',lambda *a,**k:None)
    image = torch.zeros(3,480,640)
    row = {'observation.images.wrist':image,'observation.images.top':image,
           'observation.state':torch.zeros(6),'action':torch.zeros(50,6)}
    monkeypatch.setattr(PhysicalMotorDataset,'__getitem__',lambda *a:row)
    reader = NativeTrainingData({'prefixes':[]},'train',50,profile={'cameras':['observation.images.wrist']})
    actual = reader[0]
    assert actual['observation.images.wrist'] is image
    assert actual['observation.images.wrist'].shape==(3,480,640)
    assert 'observation.images.top' not in actual
    assert actual['action'].shape==(50,6)
