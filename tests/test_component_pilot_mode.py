"""Per-attempt mode scope with inert native data and synthetic qualification receipts."""
from copy import deepcopy
import socket

import pytest

from smart_swarm import attended_so101 as attended, lab_actions, lab_pilot, studio
from smart_swarm.lab_attempts import replace
from smart_swarm.lab_pilot_mode import selection
from smart_swarm.episode import atomic, load, sha
from smart_swarm.lab_api import HomebrainProject
from test_lab_setup_native_current import qualification
from test_manual_input_mode import snapshots as manual_snapshots


DATASET = 'ds_aaaaaaaaaaaaaaaa'


@pytest.fixture
def qualified_leader(tmp_path, monkeypatch):
    config = {'data_root':tmp_path/'swarm','studio_project':tmp_path/'studio'}
    config['data_root'].mkdir()
    native,receipt = qualification(config,'leader')
    native['native_resources'] = {'disk_free_bytes':10*1024**3}
    folder = config['studio_project']/'data'/DATASET
    folder.mkdir(parents=True)
    atomic(folder/'dataset.json',{'dataset_id':DATASET})
    exporter = config['studio_project']/'scripts/export_lerobot.py'
    exporter.parent.mkdir();exporter.write_text('# Inert test fixture; never executed.\n')
    window = config['data_root']/'lab/attended-window.json'
    atomic(window,{'input_mode':'manual','homebrain_boot_id':load(receipt)['homebrain_boot_id'],
                   'started_monotonic_ns':300,'meaning':'Incomplete unrelated manual fixture window'})
    calls = []
    def binding(_config, *, create=False):
        calls.append(('binding',create))
        return {'dataset_id':DATASET}
    def request(_config, endpoint, body=None):
        calls.append((endpoint,deepcopy(body)))
        if endpoint.startswith('/api/episodes/'):
            return []
        assert endpoint=='/api/record/start'
        return {'dataset_id':DATASET,'session_id':'session-fixture','settings':{'input_mode':body['input_mode']}}
    def denied(*_args, **_kwargs):
        raise AssertionError('No hardware, network, service or process may run in this fixture')
    monkeypatch.setattr(socket.socket,'connect',denied)
    for module in [studio,attended]:
        monkeypatch.setattr(module,'native_status',lambda _:deepcopy(native))
        monkeypatch.setattr(module,'native_binding',binding)
    monkeypatch.setattr(attended,'require_recording_lease',lambda _:None)
    monkeypatch.setattr(lab_pilot,'native_binding',binding)
    monkeypatch.setattr(lab_pilot,'native_request',request)
    monkeypatch.setattr(studio,'native_request',request)
    return config,native,receipt,window,calls


def test_default_component_prepare_uses_valid_leader_receipt_despite_incomplete_manual_window(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    original = {path:sha(path) for path in [receipt,window]}
    assert attended.attended_status(config,native,'leader')['current']
    assert not attended.attended_status(config,native,'manual')['current']
    state = lab_pilot.start(config,'component-pilot-1')
    assert state['input_mode']=='leader'
    assert {path:sha(path) for path in original}==original
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_unprepared_component_operator_defaults_to_original_leader_not_station_window(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        assert snapshot['project_state']['operator']['input_mode']['selected']=='leader'
        assert snapshot['project_state']['input_mode']=='leader'
        assert snapshot['project_state']['input_mode_bound'] is False
    finally:
        project.close()


def test_component_metadata_never_reads_unrelated_station_mode_selection(qualified_leader, monkeypatch):
    config,native,receipt,window,calls = qualified_leader
    def unrelated(_config):
        raise AssertionError('The unrelated station selection cannot govern a component pilot')
    monkeypatch.setattr('smart_swarm.so101_modes.selected',unrelated)
    lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        assert snapshot['project_state']['input_mode']=='leader'
        assert snapshot['project_state']['input_mode_bound']
    finally:
        project.close()


def manual_receipt(config, native):
    before,after = manual_snapshots()
    leader = load(attended.receipt_path(config,'leader'))
    atomic(attended.receipt_path(config,'manual'),{'schema':attended.SCHEMA,'input_mode':'manual',
           'homebrain_boot_id':leader['homebrain_boot_id'],'before':before,'after':after,
           'started_monotonic_ns':100,'finished_monotonic_ns':200,
           'operator_confirmed_framing_tracking_and_stop':True,'scope':'Synthetic fixture, never physical evidence'})
    resources = native['native_resources']
    native.clear();native.update(after,native_resources=resources)


def test_component_readiness_default_is_leader_and_manual_still_needs_its_own_receipt(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    assert attended.pilot_readiness(config)['input_mode']=='leader'
    assert attended.pilot_readiness(config)['status']=='READY_FOR_SO101_PILOT'
    assert attended.pilot_readiness(config,'manual')['status']=='SOFTWARE_READY_AWAITING_ATTENDED_CHECK'
    with pytest.raises(ValueError,match='attended SO101 manual'):
        lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})
    assert not lab_pilot.pilot_path(config,'component-pilot-1').exists()
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_leader_prepare_survives_later_manual_readback_omission_without_qualifying_manual(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    native['native_saved_calibration'] = {'valid':True,'sha256':{'leader':'a'*64,'follower':'b'*64},
        'source':'validated_saved_calibration_files','live_readback':False,'checked_monotonic_ns':300}
    native['native_following_readback'].update(input_mode='manual',explicit_input_mode='manual',phase='manual')
    native['native_following_readback']['calibration_sha256']['leader']=None
    native['native_calibration_readback']['leader']=None
    original = sha(receipt)
    state = lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    assert state['input_mode']=='leader' and sha(receipt)==original
    assert not attended.attended_status(config,native,'manual')['current']
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_bound_prepare_is_immutable_and_global_window_does_not_switch_it(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    state = lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    path = lab_pilot.pilot_path(config,'component-pilot-1')
    original = sha(path)
    with pytest.raises(ValueError,match='cannot be changed'):
        lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})
    assert lab_pilot.start(config,'component-pilot-1')==state and sha(path)==original
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        assert snapshot['project_state']['input_mode']=='leader'
        assert snapshot['project_state']['input_mode_bound'] is True
        assert snapshot['project_state']['operator']['input_mode']['bound'] is True
        assert 'prepared native leader' in snapshot['instruction']
    finally:
        project.close()


def test_manual_binding_and_native_start_remain_manual_after_station_switches_to_leader(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    manual_receipt(config,native)
    lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})
    atomic(window,{'input_mode':'leader','meaning':'Unrelated later station selection'})
    native.update(teleoperation_active=True,native_arm_hardware_open=True)
    before = sha(lab_pilot.pilot_path(config,'component-pilot-1'))
    with pytest.raises(ValueError,match='prepared pilot dataset and input mode'):
        lab_actions.native_start(config,'component-pilot-1',DATASET,{},
                                 {'explicit_user_start':True,'input_mode':'leader'})
    assert not any(path=='/api/record/start' for path,_ in calls)
    lab_actions.native_start(config,'component-pilot-1',DATASET,{}, {'explicit_user_start':True})
    writes = [(path,body) for path,body in calls if path=='/api/record/start']
    assert len(writes)==1 and writes[0][1]['input_mode']=='manual'
    assert sha(lab_pilot.pilot_path(config,'component-pilot-1'))==before
    assert selection(config,'component-pilot-1')['selected']=='manual'
    with pytest.raises(ValueError,match='explicit operator start and idle native writer'):
        lab_actions.native_start(config,'component-pilot-1',DATASET,{}, {'explicit_user_start':True})
    assert sum(path=='/api/record/start' for path,_ in calls)==1


def test_legacy_unbound_prepared_attempt_requires_explicit_mode_binding_and_keeps_its_data(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    path = lab_pilot.pilot_path(config,'component-pilot-1')
    legacy = {'task_id':'component-pilot-1','task_kind':'component_pilot','status':'placement_recording',
              'studio_dataset_id':DATASET,'preexisting_native_episode_ids':['older-retained-episode'],
              'existing_annotation':'preserve'}
    atomic(path,legacy)
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        assert snapshot['project_state']['input_mode_bound'] is False
        assert snapshot['permitted_actions']==['start','close_incomplete']
        assert snapshot['project_state']['operator']['phase_authority']['control_target'] is None
    finally:
        project.close()
    with pytest.raises(ValueError,match='explicit input mode'):
        lab_actions.native_start(config,'component-pilot-1',DATASET,{},
                                 {'explicit_user_start':True,'input_mode':'leader'})
    bound = lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    assert all(bound[key]==value for key,value in legacy.items())
    assert bound['input_mode']=='leader' and bound['attended_qualification']['current']
    assert bound['motor_training_eligible'] is False
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_started_legacy_provenance_is_authoritative_and_read_only(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    path = lab_pilot.pilot_path(config,'component-pilot-1')
    legacy = {'task_id':'component-pilot-1','status':'placement_recording','studio_dataset_id':DATASET,
              'preexisting_native_episode_ids':[]}
    atomic(path,legacy)
    opened = path.parent/'component-pilot-1-native-start.json'
    atomic(opened,{'input_mode':'manual','dataset_id':DATASET,
                  'acknowledgement':{'session_id':'legacy-session','settings':{'input_mode':'manual'}}})
    originals = {p:sha(p) for p in [path,opened,receipt,window]}
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        assert snapshot['project_state']['input_mode']=='manual'
        assert snapshot['project_state']['input_mode_bound'] is False
        assert snapshot['project_state']['operator']['input_mode']['source']=='native_recording_provenance'
        assert snapshot['project_state']['operator']['phase_authority']['control_target']=='so101'
        assert 'finish_recording' in snapshot['permitted_actions']
    finally:
        project.close()
    with pytest.raises(ValueError,match='cannot be changed'):
        lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    assert lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})==legacy
    assert {p:sha(p) for p in originals}==originals


def test_replacement_retains_prepared_mode_and_rechecks_that_modes_qualification(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    manual_receipt(config,native)
    state = lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})
    state.update(status='incomplete',reason='Synthetic interrupted native attempt')
    path = lab_pilot.pilot_path(config,'component-pilot-1');atomic(path,state)
    original = sha(path)
    item = replace(config,'component-pilot-1',{'reason_code':'technical_invalidity'})
    assert item['input_mode']=='manual'
    atomic(window,{'input_mode':'leader'})
    assert selection(config,item['attempt_id'])['selected']=='manual'
    with pytest.raises(ValueError,match='cannot be changed'):
        lab_pilot.start(config,item['attempt_id'],{'input_mode':'leader'})
    current = lab_pilot.start(config,item['attempt_id'])
    assert current['input_mode']=='manual' and current['studio_dataset_id']==DATASET
    assert sha(path)==original and not any(path=='/api/record/start' for path,_ in calls)


def test_recording_dataset_must_match_prepared_attempt(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    with pytest.raises(ValueError,match='prepared pilot dataset and input mode'):
        lab_actions.native_start(config,'component-pilot-1','foreign-dataset',{},
                                 {'explicit_user_start':True,'input_mode':'leader'})
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_active_native_controller_must_match_prepared_mode_before_recording(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    native.update(teleoperation_active=True,native_arm_hardware_open=True)
    native['native_following_readback']['input_mode']='manual'
    with pytest.raises(ValueError,match='active native SO101 input mode differs'):
        lab_actions.native_start(config,'component-pilot-1',DATASET,{}, {'explicit_user_start':True})
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_replacement_cannot_inherit_other_modes_qualification(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    manual_receipt(config,native)
    state = lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})
    state.update(status='incomplete',reason='Synthetic interrupted attempt')
    atomic(lab_pilot.pilot_path(config,'component-pilot-1'),state)
    item = replace(config,'component-pilot-1',{'reason_code':'technical_invalidity'})
    attended.receipt_path(config,'manual').unlink()
    atomic(window,{'input_mode':'leader'})
    with pytest.raises(ValueError,match='attended SO101 manual'):
        lab_pilot.start(config,item['attempt_id'])
    assert not lab_pilot.pilot_path(config,item['attempt_id']).exists()
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_legacy_default_start_is_original_leader_provenance(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    state = {'studio_dataset_id':DATASET,'status':'placement_recording'}
    path = lab_pilot.pilot_path(config,'component-pilot-1');atomic(path,state)
    atomic(path.parent/'component-pilot-1-native-start.json',
           {'dataset_id':DATASET,'acknowledgement':{'session_id':'legacy-original-native-session'}})
    selected = selection(config,'component-pilot-1')
    assert selected=={'selected':'leader','bound':False,'source':'native_recording_provenance'}
    with pytest.raises(ValueError,match='cannot be changed'):
        lab_pilot.start(config,'component-pilot-1',{'input_mode':'manual'})


def test_leader_binding_never_bypasses_existing_device_checks(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    native['inventory_present']['leader']=False
    with pytest.raises(ValueError,match='required native leader arm devices'):
        lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    assert not lab_pilot.pilot_path(config,'component-pilot-1').exists()
    assert not any(path=='/api/record/start' for path,_ in calls)


@pytest.mark.parametrize('change',['changed_calibration','missing_receipt','unconfirmed_receipt'])
def test_leader_raw_preparation_retains_missing_scientific_qualification_honestly(qualified_leader, change):
    config,native,receipt,window,calls = qualified_leader
    if change=='changed_calibration':native['native_following_readback']['calibration_sha256']['leader']='c'*64
    if change=='missing_receipt':receipt.unlink()
    if change=='unconfirmed_receipt':
        value=load(receipt);value['operator_confirmed_framing_tracking_and_stop']=False;atomic(receipt,value)
    state = lab_pilot.start(config,'component-pilot-1',{'input_mode':'leader'})
    assert state['attended_qualification']['current'] is False
    assert state['scientific_admission']=='pending_attended_qualification'
    assert state['motor_training_eligible'] is False
    if receipt.exists():
        assert load(receipt).get('operator_confirmed_framing_tracking_and_stop') is (change!='unconfirmed_receipt')
    assert not any(path=='/api/record/start' for path,_ in calls)
