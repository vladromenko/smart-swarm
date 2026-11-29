"""Mocked native receipts verify software scope, never physical qualification."""
from copy import deepcopy
import json
from pathlib import Path
import time

import pytest

from smart_swarm import lab_actions, lab_technical as technical
from smart_swarm.episode import atomic, load, sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_cards import revision, task_list
from smart_swarm.lab_progress import progress


class NativeFixture:
    def __init__(self, root):
        self.root = root
        self.metadata = None
        self.rows = []
        self.calls = []
        self.raw = {'active':False,'state':'idle'}
        self.lease_checks = []
        self.lease = {'active':{'operation_id':'fixture-common-owned-operation'},'lease_seconds':.7}
        self.resources = {'memory_available_bytes':9*1024**3,'compute_conflicts':[]}
        self.status = dict.fromkeys(('recording_active','teleoperation_active','policy_active',
            'native_arm_hardware_open','native_stop_check_required','learning_job_active'),False)
        self.status.update(native_stop_generation=4,inventory_present={'follower':True,'leader':False,'wrist':True,'top':True},
            native_device_identities={'follower':'arm','leader':None,'wrist':'cam-wrist','top':'cam-top'},
            native_camera_preview={'wrist':{'fresh':True},'top':{'fresh':True}},
            native_stop_state={'teleoperation':'devices_closed','recording':'devices_closed'},
            native_calibration_readback={'follower':True},native_calibration_readback_monotonic_ns={'follower':time.monotonic_ns()},
            native_following_readback={'state':'teleoperating','phase':'manual','source':'hardware','input_mode':'manual',
                'last_sample_ns':time.monotonic_ns(),'samples':3,'error':None,'stop_errors':[],
                'calibration_sha256':{'follower':'a'*64}})

    def request(self, config, endpoint, body=None):
        self.calls.append((endpoint,deepcopy(body)))
        if endpoint=='/api/status':
            return {'datasets':[deepcopy(self.metadata)] if self.metadata else [],'resources':self.resources,'recording':dict(self.raw)}
        if endpoint=='/api/datasets':
            folder = self.root/'actual-native-storage'/'ds_aaaaaaaaaaaaaaaa'
            folder.mkdir(parents=True)
            self.metadata = {key:body[key] for key in ('name','task','source','camera_mode')}
            self.metadata.update(dataset_id=folder.name,path=str(folder),settings=dict(body))
            atomic(folder/'dataset.json',self.metadata)
            return deepcopy(self.metadata)
        if endpoint.startswith('/api/episodes/'):
            return deepcopy(self.rows)
        if endpoint=='/api/lab/lease':
            return deepcopy(self.lease)
        if endpoint=='/api/lab/manual/capabilities':
            return {'input_mode':'manual','joints':[{'min':-100.,'max':100.} for _ in range(6)]}
        if endpoint=='/api/record/start':
            self.raw = {'active':True,'state':'recording','dataset_id':self.metadata['dataset_id'],
                        'session_id':'native-session-fixture','episode_id':'episode-fixture'}
            self.status.update(recording_active=True,teleoperation_active=False)
            return dict(self.raw)
        assert endpoint=='/api/lab/record/finish'
        assert body=={'dataset_id':self.raw['dataset_id'],'session_id':self.raw['session_id']}
        return self.finish()

    def enable_manual(self):
        self.status.update(teleoperation_active=True,native_arm_hardware_open=True)
        self.status['native_following_readback']['last_sample_ns'] = time.monotonic_ns()

    def finish(self):
        folder = Path(self.metadata['path'])/'episodes'/self.raw['episode_id']
        folder.mkdir(parents=True)
        frames = folder/'frames.jsonl'
        frames.write_text(json.dumps({'frame_id':0,'input_mode':'manual','fixture_only':True})+'\n')
        metadata = {'dataset_id':self.metadata['dataset_id'],'episode_id':folder.name,'session_id':self.raw['session_id'],
            'status':'complete','source':'hardware','input_mode':'manual','task':self.metadata['task'],
            'frames':1,'frames_sha256':sha(frames),'data_kind':technical.PURPOSE,
            **{key:technical.SETTINGS[key] for key in ('recording_protocol','recording_actor','user_attended_authorization','training_demonstration')}}
        atomic(folder/'episode.json',metadata)
        self.rows = [{'id':folder.name,'storage':'episodes','metadata':metadata}]
        self.raw.update(active=False,state='idle',hardware_open=False,hardware_stop_state='devices_closed')
        self.status.update(recording_active=False,native_arm_hardware_open=False)
        return dict(self.raw)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    native = NativeFixture(tmp_path)
    config = {'data_root':tmp_path/'swarm','studio_project':tmp_path/'unrelated-old-location'}
    (config['data_root']/'lab').mkdir(parents=True)
    monkeypatch.setattr('smart_swarm.studio.native_request',native.request)
    monkeypatch.setattr('smart_swarm.studio.native_status',lambda _:deepcopy(native.status))
    monkeypatch.setattr('smart_swarm.studio.require_recording_lease',lambda _:native.lease_checks.append('checked-and-released'))
    return config,native


def test_visible_card_and_native_preparation_do_not_change_placement_or_progress(fixture):
    config,native = fixture
    original = config['data_root']/'so101-pilot/studio-binding.json'
    original.parent.mkdir()
    original.write_bytes(b'{"original_placement_binding":"preserve"}')
    project = HomebrainProject(config)
    try:
        cards = project.tasks(group='station_setup')['tasks']
        card, = [row for row in cards if row['task_id']==technical.TASK]
        assert card['eligibility']=='never_training_demonstration' and card['split']=='excluded'
        assert card['native']['recording_actor']=='codex_agent' and card['outcome_requirements']==[]
        assert len(task_list(config,group='component_pilot')['tasks'])==4
        before = progress(config)
        technical.prepare(config,{})
        snapshot = project.snapshot(technical.TASK)
        operator = snapshot['project_state']['operator']
        assert snapshot['state']=='prepared' and snapshot['robot_id']=='so101'
        assert operator['task_kind']==technical.PURPOSE and operator['observation_fields']==[]
        assert operator['input_mode']['supported']==['manual']
        assert operator['phase_authority']['control_target']=='so101'
        assert len(operator['participants'])==1 and operator['next_eligible_task']['task_id'] is None
        assert progress(config)==before and snapshot['blockers']==[]
        assert original.read_bytes()==b'{"original_placement_binding":"preserve"}'
        assert not list((config['data_root']/'so101-pilot').glob('attended-preflight*'))
        assert not any('/teleoperation/' in endpoint or endpoint=='/api/record/start' for endpoint,_ in native.calls)
    finally:
        project.close()


def run_inline(project, identifier, request):
    value = lab_actions.execute(project.domain.config,request)
    project.domain.store.complete(identifier,{'status':'accepted','operation_id':identifier,
        'resulting_revision':revision(project.domain.config,request['target_id']),
        'reason':None,'native_acknowledgement':value,'receipts':[]})


def action(project, name, arguments=None):
    current = project.snapshot(technical.TASK)
    request = {'contract_version':'homebrain.lab.v1','project_id':'smart-swarm','session_id':technical.TASK,
        'target_id':technical.TASK,'action':name,'arguments':arguments or {},'expected_revision':current['revision'],
        'idempotency_key':'technical-fixture-'+name}
    result = project.action(request)
    deadline = time.monotonic()+2
    while result['status']=='pending' and time.monotonic()<deadline:
        time.sleep(.005)
        result = project.operation(result['operation_id'])
    assert result['status']=='accepted'
    return request,result


def test_facade_record_finish_raw_refresh_and_reload_are_exact_and_never_admitted(fixture, monkeypatch):
    config,native = fixture
    project = HomebrainProject(config)
    monkeypatch.setattr(project.domain,'perform',lambda identifier,request:run_inline(project,identifier,request))
    try:
        action(project,'start')
        native.enable_manual()
        request,result = action(project,'start_recording',{'explicit_user_start':True,'input_mode':'manual'})
        assert project.action(request)['operation_id']==result['operation_id']
        assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==1
        assert project.snapshot(technical.TASK)['state']=='record' and native.status['teleoperation_active'] is False
        action(project,'finish_recording')
        action(project,'refresh')
        saved = technical.state(config)
        assert saved['raw_save']['recording']['episode_id']=='episode-fixture'
        assert saved['raw_save']['native_session_id']=='native-session-fixture'
        assert saved['raw_save']['recording_actor']=='codex_agent' and saved['raw_save']['outcome']=='unknown'
        assert saved['raw_save']['training_demonstration'] is False and saved['scientific_admission']=='excluded'
        assert 'outcome_observation' not in saved and progress(config)['attempts']==0
        digest = sha(Path(saved['raw_save']['episode_manifest']))
    finally:
        project.close()
    reopened = HomebrainProject(config)
    try:
        snapshot = reopened.snapshot(technical.TASK)
        assert snapshot['native_ids']['native_episode_id']=='episode-fixture'
        assert snapshot['state']=='review' and snapshot['permitted_actions']==['refresh']
        assert snapshot['project_state']['operator']['phase_authority']['control_target'] is None
        assert snapshot['robot_id']=='so101' and len(snapshot['receipts'])>=3
        assert sha(Path(technical.state(config)['raw_save']['episode_manifest']))==digest
    finally:
        reopened.close()


@pytest.mark.parametrize('change', ['missing_calibration','stale_sample','stale_camera','wrong_mode','missing_lease','policy'])
def test_diagnostic_native_guards_fail_before_recording(fixture, change):
    config,native = fixture
    technical.prepare(config,{})
    native.enable_manual()
    if change=='missing_calibration':native.status['native_calibration_readback']['follower']=False
    if change=='stale_sample':native.status['native_following_readback']['last_sample_ns']=1
    if change=='stale_camera':native.status['native_camera_preview']['top']['fresh']=False
    if change=='wrong_mode':native.status['native_following_readback']['input_mode']='leader'
    if change=='missing_lease':native.lease['active']=None
    if change=='policy':native.status['policy_active']=True
    with pytest.raises(ValueError):
        technical.start_native(config,native.metadata['dataset_id'],native.raw,{'explicit_user_start':True,'input_mode':'manual'})
    assert not any(endpoint=='/api/record/start' for endpoint,_ in native.calls)
    assert not (config['data_root']/'lab'/f'{technical.TASK}-native-start.json').exists()


@pytest.mark.parametrize('memory_gib',[3,7])
def test_browser_and_cpu_model_memory_classification_does_not_block_cpu_recording(fixture,memory_gib):
    config,native = fixture
    native.resources.update(memory_available_bytes=memory_gib*1024**3,compute_conflicts=[
        {'name':'firefox-kiosk','reason':'foreign high-memory process; unified GPU/RAM conflict'},
        {'name':'llama-server CPU Qwen','reason':'foreign high-memory process; unified GPU/RAM conflict'}])
    technical.prepare(config,{})
    native.enable_manual()
    result = technical.start_native(config,native.metadata['dataset_id'],native.raw,
                                    {'explicit_user_start':True,'input_mode':'manual'})
    assert result['state']=='recording'
    assert sum(endpoint=='/api/record/start' for endpoint,_ in native.calls)==1
    assert native.lease_checks==['checked-and-released','checked-and-released']
    assert native.resources['compute_conflicts']


def test_placement_qualification_stays_pending_and_scientific_actions_are_rejected(fixture, monkeypatch):
    config,native = fixture
    technical.prepare(config,{})
    native.enable_manual()
    monkeypatch.setattr('smart_swarm.attended_so101.attended_status',lambda *_:{'current':False})
    atomic(config['data_root']/'lab/component-pilot-1.json',
           {'studio_dataset_id':native.metadata['dataset_id'],'input_mode':'manual'})
    with pytest.raises(ValueError,match='attended'):
        lab_actions.native_start(config,'component-pilot-1',native.metadata['dataset_id'],native.raw,
                                 {'explicit_user_start':True,'input_mode':'manual'})
    for name in ('observe_pilot','review_pilot','mark','reveal','review','start_mobile'):
        with pytest.raises(ValueError,match='Only explicit technical'):
            lab_actions.execute(config,{'target_id':technical.TASK,'action':name,'arguments':{}})
    with pytest.raises(ValueError,match='explicit manual'):
        technical.start_native(config,native.metadata['dataset_id'],native.raw,{'explicit_user_start':True,'input_mode':'leader'})
    assert not any(endpoint=='/api/record/start' for endpoint,_ in native.calls)


def test_raw_receipt_rejects_foreign_or_relabelled_episode_and_changed_source(fixture):
    config,native = fixture
    technical.prepare(config,{})
    native.enable_manual()
    technical.start_native(config,native.metadata['dataset_id'],native.raw,{'explicit_user_start':True,'input_mode':'manual'})
    lab_actions.native_record(config,technical.TASK,'finish_recording',{})
    native.rows[0]['metadata']['session_id']='foreign-session'
    assert technical.refresh(config)['status']=='pending'
    native.rows[0]['metadata']['session_id']='native-session-fixture'
    native.rows[0]['metadata']['recording_actor']='human'
    with pytest.raises(ValueError,match='classification'):
        technical.refresh(config)
    native.rows[0]['metadata']['recording_actor']='codex_agent'
    assert technical.refresh(config)['status']=='saved'
    manifest = Path(technical.state(config)['raw_save']['episode_manifest'])
    (manifest.parent/'frames.jsonl').write_text('{}\n{}\n')
    with pytest.raises(ValueError,match='count changed'):
        technical.refresh(config)


def test_diagnostic_uses_native_duration_default_and_never_changes_motion_limits():
    from smart_swarm.lab_technical import SETTINGS
    assert 'episode_seconds' not in SETTINGS
    assert not {'max_step_degrees','max_speed_degrees_s','max_gripper_step'} & SETTINGS.keys()


def test_active_native_controller_has_no_stop_errors_until_it_is_stopped(fixture):
    config,native=fixture
    technical.prepare(config,{})
    native.enable_manual()
    native.status['native_following_readback']['stop_errors']=None
    result=technical.require_manual_control(config,native.status)
    assert result is None
    native.status['native_following_readback']['stop_errors']=['Torque disable unconfirmed']
    with pytest.raises(ValueError,match='Start the native manual controller'):
        technical.require_manual_control(config,native.status)
