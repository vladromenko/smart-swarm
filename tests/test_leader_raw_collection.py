"""Offline fixtures separate raw native capture from scientific qualification."""
from copy import deepcopy

import pytest

from smart_swarm import attended_so101 as attended, lab_actions, lab_pilot, lab_pilot_save as saving, studio
from smart_swarm.episode import atomic, load, sha
from smart_swarm.lab_operator import following
from test_component_pilot_mode import qualified_leader, DATASET
from test_lab_pilot_save_binding import pilot, episode, TASK, SESSION


def test_unconfirmed_original_leader_can_prepare_and_start_without_scientific_admission(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    receipt.unlink()
    original = sha(window)
    prepared = lab_pilot.start(config,TASK,{'input_mode':'leader'})
    assert prepared['attended_qualification']['current'] is False
    assert prepared['scientific_admission']=='pending_attended_qualification'
    assert prepared['motor_training_eligible'] is False
    native.update(teleoperation_active=True,native_arm_hardware_open=True)
    lab_actions.native_start(config,TASK,DATASET,{}, {'explicit_user_start':True,'input_mode':'leader'})
    writes = [body for path,body in calls if path=='/api/record/start']
    assert writes==[{'dataset_id':DATASET,'episode_count':1,'auto_advance':False,
                    'input_mode':'leader','expected_stop_generation':native['native_stop_generation']}]
    started = load(config['data_root']/'lab'/f'{TASK}-native-start.json')
    assert started['acknowledgement']['session_id']=='session-fixture'
    assert started['attended_qualification']['current'] is False
    assert not receipt.exists() and sha(window)==original


@pytest.mark.parametrize('failure',['camera','device','stop','busy','lease'])
def test_unqualified_leader_still_requires_native_idle_camera_device_stop_and_reservation(qualified_leader, monkeypatch, failure):
    config,native,receipt,window,calls = qualified_leader
    receipt.unlink()
    if failure=='camera':native['native_camera_preview']['top']['fresh']=False
    if failure=='device':native['native_device_identities']['leader']=None
    if failure=='stop':native['native_stop_check_required']=True
    if failure=='busy':native['recording_active']=True
    if failure=='lease':
        def unavailable(_config):raise ValueError('Native resource reservation unavailable')
        monkeypatch.setattr(attended,'require_recording_lease',unavailable)
    with pytest.raises(ValueError):
        lab_pilot.start(config,TASK,{'input_mode':'leader'})
    assert not lab_pilot.pilot_path(config,TASK).exists()
    assert not any(path=='/api/record/start' for path,_ in calls)


@pytest.mark.parametrize('failure',['explicit_start','busy_writer','different_dataset','different_mode'])
def test_raw_leader_keeps_native_start_identity_and_explicit_owner_handover_guards(qualified_leader, failure):
    config,native,receipt,window,calls = qualified_leader
    receipt.unlink()
    lab_pilot.start(config,TASK,{'input_mode':'leader'})
    native.update(teleoperation_active=True,native_arm_hardware_open=True)
    arguments = {'explicit_user_start':True,'input_mode':'leader'}
    if failure=='explicit_start':arguments['explicit_user_start']=False
    if failure=='different_mode':native['native_following_readback']['input_mode']='manual'
    with pytest.raises(ValueError):
        lab_actions.native_start(config,TASK,'ds_wrong' if failure=='different_dataset' else DATASET,
                                 {'active':failure=='busy_writer'},arguments)
    assert not (config['data_root']/'lab'/f'{TASK}-native-start.json').exists()
    assert not any(path=='/api/record/start' for path,_ in calls)


def test_native_start_rejection_is_preserved_without_forging_a_success_receipt(qualified_leader, monkeypatch):
    config,native,receipt,window,calls = qualified_leader
    receipt.unlink()
    lab_pilot.start(config,TASK,{'input_mode':'leader'})
    native.update(teleoperation_active=True,native_arm_hardware_open=True)
    def reject(_config, endpoint, body=None):
        assert endpoint=='/api/record/start' and body['expected_stop_generation']==native['native_stop_generation']
        raise ValueError('Inert original native calibration rejection')
    monkeypatch.setattr(studio,'native_request',reject)
    with pytest.raises(ValueError,match='original native calibration rejection'):
        lab_actions.native_start(config,TASK,DATASET,{}, {'explicit_user_start':True})
    assert not (config['data_root']/'lab'/f'{TASK}-native-start.json').exists()
    assert not receipt.exists()


def test_unqualified_distributed_leader_still_cannot_start(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    receipt.unlink()
    with pytest.raises(ValueError,match='attended SO101 leader'):
        lab_actions.native_start(config,'development-1',DATASET,{}, {'explicit_user_start':True,'input_mode':'leader'})
    assert not any(path=='/api/record/start' for path,_ in calls)


@pytest.mark.parametrize('capture_qualified',[False,True])
def test_saved_review_uses_capture_qualification_without_discarding_raw_export_or_human_observation(pilot, monkeypatch, capture_qualified):
    config,path = pilot
    row = episode(config,'ep_current',SESSION)
    manifest = config['studio_project']/'data'/DATASET/'episodes'/row['id']/'episode.json'
    state = load(path)
    observation = {'outcome':'placement_succeeded','assistance':'attended_native_motion'}
    state.update(raw_save={'episode_manifest':str(manifest)},outcome_observation=observation,
                 attended_qualification={'current':not capture_qualified})
    atomic(path,state)
    opened = path.parent/f'{TASK}-native-start.json'
    receipt = load(opened)
    receipt['attended_qualification']={'current':capture_qualified,'reason':'Synthetic capture status only'}
    atomic(opened,receipt)
    source_digest,receipt_digest = sha(manifest),sha(opened)
    export = {'status':'verified','path':'inert-original-native-export'}
    monkeypatch.setattr(studio,'validate_story_episode',lambda *_:{'fixture_only':True})
    monkeypatch.setattr(saving,'consume_export',lambda *_:deepcopy(export))
    result = saving.review(config,TASK)
    saved = load(path)
    assert result['status']=='verified' and result['native_export']==export
    assert result['motor_training_eligible'] is False and saved['outcome_observation']==observation
    assert sha(manifest)==source_digest and sha(opened)==receipt_digest
    assert result['classification']==('pilot_motor_candidate' if capture_qualified else 'pending_attended_qualification')
    if not capture_qualified:
        assert result['scientific_eligible'] is False
        assert saved['scientific_admission']=='pending_attended_qualification'


def test_unconfirmed_leader_station_can_open_raw_pilot_but_manual_station_waits(qualified_leader):
    config,native,receipt,window,calls = qualified_leader
    receipt.unlink()
    card = {'task_id':'station-setup','dataset_intent':'technical_setup','step':'attended_setup'}
    assert following(config,card)['task_id'] is None
    atomic(window,{'input_mode':'leader'})
    assert following(config,card)['task_id']==TASK
    assert not receipt.exists() and not any(path=='/api/record/start' for path,_ in calls)
