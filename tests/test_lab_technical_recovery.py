"""Inert native catalog fixtures; these tests never establish physical readiness."""
from copy import deepcopy
from pathlib import Path
import socket

import pytest

from smart_swarm import lab_technical as technical
from smart_swarm.episode import atomic, load, sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_cards import task_list
from smart_swarm.lab_progress import progress
from test_lab_technical import NativeFixture, action, run_inline


class NativeCatalog(NativeFixture):
    def __init__(self, root):
        super().__init__(root)
        self.catalog = []

    def request(self, config, endpoint, body=None):
        if endpoint=='/api/datasets':
            self.calls.append((endpoint,deepcopy(body)))
            folder = self.root/'actual-native-storage'/('ds_'+format(len(self.catalog)+1,'016x'))
            folder.mkdir(parents=True)
            self.metadata = {key:body[key] for key in ('name','task','source','camera_mode')}
            self.metadata.update(dataset_id=folder.name,path=str(folder),settings=dict(body))
            self.catalog.append(deepcopy(self.metadata))
            atomic(folder/'dataset.json',self.metadata)
            return deepcopy(self.metadata)
        value = super().request(config,endpoint,body)
        if endpoint=='/api/status':
            value['datasets'] = deepcopy(self.catalog)
        if endpoint.startswith('/api/episodes/'):
            dataset = endpoint.split('/')[3].split('?')[0]
            value = [row for row in value if row['metadata']['dataset_id']==dataset]
        return value


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    native = NativeCatalog(tmp_path)
    config = {'data_root':tmp_path/'swarm','studio_project':tmp_path/'unrelated-old-location'}
    (config['data_root']/'lab').mkdir(parents=True)
    monkeypatch.setattr('smart_swarm.studio.native_request',native.request)
    monkeypatch.setattr('smart_swarm.studio.native_status',lambda _:deepcopy(native.status))
    monkeypatch.setattr('smart_swarm.studio.require_recording_lease',lambda _:native.lease_checks.append('checked-and-released'))
    def unavailable(*_args, **_kwargs):
        raise AssertionError('No real network or hardware is permitted by this fixture')
    monkeypatch.setattr(socket.socket,'connect',unavailable)
    return config,native


def stopped_episode(config, native, storage='quarantine'):
    technical.prepare(config,{})
    native.enable_manual()
    technical.start_native(config,native.metadata['dataset_id'],native.raw,
                           {'explicit_user_start':True,'input_mode':'manual'})
    native.finish()
    if storage=='quarantine':
        row = native.rows[0]
        original = Path(native.metadata['path'])/'episodes'/row['id']
        destination = original.parent.parent/'quarantine'/row['id']
        destination.parent.mkdir()
        original.rename(destination)
        row.update(storage=storage,metadata={**row['metadata'],'status':'incomplete'})
        atomic(destination/'episode.json',row['metadata'])
    row = native.rows[0]
    return Path(native.metadata['path'])/row['storage']/row['id']


@pytest.mark.parametrize('storage',['episodes','quarantine'])
def test_stopped_exact_episode_is_retained_without_native_finish_or_success(recovery, storage):
    config,native = recovery
    folder = stopped_episode(config,native,storage)
    original = {path.name:sha(path) for path in folder.iterdir()}
    result = technical.execute(config,'finish_recording',{})
    saved = technical.state(config)
    assert result['status']=='incomplete' and result['interrupted_before_finish']
    assert saved['retained_native']['storage']==storage and saved['interrupted_before_finish']
    assert saved['retained_native']['native_request_sent'] is False
    assert saved['retained_native']['outcome']=='unknown' and not saved['training_demonstration']
    assert saved['scientific_admission']=='excluded' and 'outcome_observation' not in saved
    assert {path.name:sha(path) for path in folder.iterdir()}==original
    assert not any(endpoint=='/api/lab/record/finish' for endpoint,_ in native.calls)
    assert technical.present(config)['allowed_actions']==['replace_attempt']
    assert progress(config)['attempts']==0
    if storage=='episodes':
        assert saved['raw_save']['recording']['episode_id']==native.raw['episode_id']
    else:
        assert 'raw_save' not in saved


@pytest.mark.parametrize('change',['raw_dataset','raw_session','catalog_session','actor','open','busy','missing_episode'])
def test_foreign_or_unconfirmed_stopped_attempt_is_never_attached(recovery, change):
    config,native = recovery
    stopped_episode(config,native)
    before = sha(technical.state_path(config))
    if change=='raw_dataset':native.raw['dataset_id']='ds_'+'f'*16
    if change=='raw_session':native.raw['session_id']='foreign-session'
    if change=='catalog_session':native.rows[0]['metadata']['session_id']='foreign-session'
    if change=='actor':native.rows[0]['metadata']['recording_actor']='human'
    if change=='open':native.raw['hardware_open']=True
    if change=='busy':native.status['teleoperation_active']=True
    if change=='missing_episode':native.rows=[]
    with pytest.raises(ValueError):
        technical.execute(config,'finish_recording',{})
    assert sha(technical.state_path(config))==before
    assert not (config['data_root']/'lab'/f'{technical.TASK}-native-finish.json').exists()
    assert not any(endpoint=='/api/lab/record/finish' for endpoint,_ in native.calls)


def test_explicit_replacement_has_own_binding_and_retains_parent_without_start(recovery):
    config,native = recovery
    folder = stopped_episode(config,native)
    technical.execute(config,'finish_recording',{})
    before = progress(config)
    preserved = {path:sha(path) for path in [*folder.iterdir(),technical.state_path(config),
                 config['data_root']/'lab'/f'{technical.TASK}-binding.json']}
    replacement = technical.execute(config,'replace_attempt',{'reason_code':'technical_invalidity'})
    assert technical.execute(config,'replace_attempt',{'reason_code':'technical_invalidity'})==replacement
    target = replacement['attempt_id']
    assert replacement['parent_attempt_id']==technical.TASK and replacement['split']=='excluded'
    assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==1
    assert not technical.state_path(config,target).exists()
    technical.prepare(config,{},target)
    child = technical.state(config,target)
    assert child['studio_dataset_id']!=technical.state(config)['studio_dataset_id']
    assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==1
    assert {path:sha(path) for path in preserved}==preserved and progress(config)==before
    assert len(task_list(config,group='component_pilot')['tasks'])==4
    project = HomebrainProject(config)
    try:
        parent = project.snapshot(technical.TASK)
        next_task = parent['project_state']['operator']['next_eligible_task']
        assert next_task['task_id']==target and next_task['parent_attempt_id']==technical.TASK
        assert project.snapshot(target)['state']=='prepared'
        assert project.snapshot(target)['project_state']['operator']['task_kind']==technical.PURPOSE
        assert target in {row['task_id'] for row in project.tasks(group='station_setup')['tasks']}
    finally:
        project.close()


def test_replacement_recording_requires_its_own_explicit_start_and_is_not_duplicated(recovery, monkeypatch):
    config,native = recovery
    stopped_episode(config,native)
    technical.execute(config,'finish_recording',{})
    target = technical.execute(config,'replace_attempt',{'reason_code':'technical_invalidity'})['attempt_id']
    technical.prepare(config,{},target)
    child = technical.state(config,target)
    args = {'explicit_user_start':True,'input_mode':'manual'}
    with pytest.raises(ValueError,match='Start the native manual controller'):
        technical.execute(config,'start_recording',args,target)
    native.enable_manual()
    result = technical.execute(config,'start_recording',args,target)
    assert result['dataset_id']==child['studio_dataset_id']
    with pytest.raises(ValueError,match='one explicit manual Start'):
        technical.execute(config,'start_recording',args,target)
    assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==2
    assert technical.state(config)['interrupted_before_finish']


def test_unregistered_attempt_or_replacement_of_nonfailed_check_is_rejected(recovery):
    config,native = recovery
    technical.prepare(config,{})
    with pytest.raises(ValueError,match='incomplete/rejected'):
        technical.execute(config,'replace_attempt',{'reason_code':'technical_invalidity'})
    for target in [technical.TASK+'-attempt-2',technical.TASK+'/../../foreign']:
        with pytest.raises(ValueError,match='Unknown registered'):
            technical.execute(config,'start',{},target)
    assert not (config['data_root']/'lab/replacement-attempts.json').exists()


def test_facade_retains_and_opens_explicit_replacement_after_reload(recovery, monkeypatch):
    config,native = recovery
    stopped_episode(config,native)
    project = HomebrainProject(config)
    monkeypatch.setattr(project.domain,'perform',lambda identifier,request:run_inline(project,identifier,request))
    try:
        action(project,'finish_recording')
        request,result = action(project,'replace_attempt',{'reason_code':'technical_invalidity'})
        target = result['native_acknowledgement']['attempt_id']
        assert project.action(request)['operation_id']==result['operation_id']
        assert project.snapshot(technical.TASK)['state']=='incomplete'
        assert project.snapshot(target)['state']=='prepare'
    finally:
        project.close()
    reopened = HomebrainProject(config)
    try:
        assert reopened.snapshot(technical.TASK)['native_ids']['native_episode_id']=='episode-fixture'
        assert reopened.snapshot(target)['project_state']['operator']['parent_attempt_id']==technical.TASK
        assert reopened.snapshot(target)['project_state']['operator']['phase_authority']['control_target'] is None
        assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==1
    finally:
        reopened.close()


def test_interrupted_receipt_recovers_after_process_exit_before_state_write(recovery):
    config,native = recovery
    folder = stopped_episode(config,native)
    original = technical.state_path(config).read_bytes()
    technical.execute(config,'finish_recording',{})
    receipt = config['data_root']/'lab'/f'{technical.TASK}-native-finish.json'
    digest = sha(receipt)
    technical.state_path(config).write_bytes(original)
    assert technical.refresh(config)['status']=='incomplete'
    assert technical.state(config)['retained_native']['episode_manifest']==str(folder/'episode.json')
    assert technical.execute(config,'finish_recording',{})['status']=='incomplete'
    assert sha(receipt)==digest
    assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==1
    assert not any(endpoint=='/api/lab/record/finish' for endpoint,_ in native.calls)


def test_normal_finish_repeated_readback_never_sends_another_finish(recovery):
    config,native = recovery
    technical.prepare(config,{})
    native.enable_manual()
    technical.start_native(config,native.metadata['dataset_id'],native.raw,
                           {'explicit_user_start':True,'input_mode':'manual'})
    technical.execute(config,'finish_recording',{})
    result = technical.execute(config,'finish_recording',{})
    assert result['status']=='saved' and not technical.state(config).get('interrupted_before_finish')
    assert sum(endpoint=='/api/lab/record/finish' for endpoint,_ in native.calls)==1
