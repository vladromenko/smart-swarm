"""Fresh passive component qualification is separate from the cached readiness report."""
from copy import deepcopy

import pytest

from smart_swarm import attended_so101 as attended, studio
from smart_swarm.episode import atomic, sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_pilot_mode import qualifications
from test_component_pilot_mode import qualified_leader


@pytest.fixture
def observed_native(qualified_leader, monkeypatch):
    config,native,receipt,window,effects = qualified_leader
    reads = []
    def status(_config):
        reads.append(deepcopy(native))
        return deepcopy(native)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('Snapshot qualification cannot acquire a lease, use a frozen alias or send native effects')
    monkeypatch.setattr(studio,'native_status',status)
    monkeypatch.setattr(attended,'native_status',forbidden)
    monkeypatch.setattr(attended,'require_recording_lease',forbidden)
    monkeypatch.setattr(studio,'require_recording_lease',forbidden)
    return config,native,receipt,window,effects,reads


def missing_current_live(native, input_mode='leader'):
    native['native_saved_calibration'] = {'valid':True,'sha256':{'leader':'a'*64,'follower':'b'*64},
        'source':'validated_saved_calibration_files','live_readback':False,'checked_monotonic_ns':300}
    native['native_following_readback'].update(input_mode=input_mode,explicit_input_mode=input_mode,
                                               calibration_sha256={'leader':None,'follower':None})
    native['native_calibration_readback'] = {'leader':None,'follower':None}
    native['native_stop_state'] = {'teleoperation':None,'recording':None}


def test_snapshot_replaces_no_cached_claim_and_exposes_fresh_missing_current_live_reason(observed_native):
    config,native,receipt,window,effects,reads = observed_native
    cache = config['data_root']/'lab/last-readiness.json'
    stale = {'component':{'input_mode':'manual','status':'READY_FOR_SO101_PILOT',
                         'attended_so101_check':{'current':True,'reason':'Stale synthetic cache'}}}
    atomic(cache,stale)
    original = {path:sha(path) for path in [cache,receipt,window]}
    missing_current_live(native)
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        modes = snapshot['project_state']['input_mode_qualification']
        assert snapshot['project_state']['input_mode']=='leader'
        assert not modes['leader']['current'] and not modes['manual']['current']
        assert modes['leader']['reason']=='Studio calibration live readback is unavailable for this attended check'
        assert modes['leader']['reason_code']=='CURRENT_NATIVE_READBACK_REQUIRED'
        assert modes['manual']['reason_code']=='ATTENDED_QUALIFICATION_REQUIRED'
        assert snapshot['readiness']==stale
        assert len(reads)==1 and effects==[]
        assert {path:sha(path) for path in original}==original
    finally:
        project.close()


def test_fresh_map_keeps_original_leader_independent_of_incomplete_manual_window(observed_native):
    config,native,receipt,window,effects,reads = observed_native
    stale = {'component':{'input_mode':'manual','status':'SOFTWARE_READY_AWAITING_ATTENDED_CHECK',
                         'attended_so101_check':{'current':False}}}
    atomic(config['data_root']/'lab/last-readiness.json',stale)
    project = HomebrainProject(config)
    try:
        snapshot = project.snapshot('component-pilot-1')
        modes = snapshot['project_state']['input_mode_qualification']
        assert snapshot['readiness']==stale
        assert modes['leader']['current'] and modes['leader']['input_mode']=='leader'
        assert not modes['manual']['current'] and modes['manual']['input_mode']=='manual'
        assert len(reads)==1 and effects==[]
    finally:
        project.close()


def test_each_snapshot_refreshes_both_modes_from_one_current_read_without_updating_cache(observed_native):
    config,native,receipt,window,effects,reads = observed_native
    valid = deepcopy(native)
    missing_current_live(native)
    project = HomebrainProject(config)
    try:
        first = project.snapshot('component-pilot-1')['project_state']['input_mode_qualification']
        native.clear();native.update(valid)
        second = project.snapshot('component-pilot-1')['project_state']['input_mode_qualification']
        assert not first['leader']['current'] and second['leader']['current']
        assert not second['manual']['current'] and len(reads)==2 and effects==[]
        assert not (config['data_root']/'lab/last-readiness.json').exists()
    finally:
        project.close()


def test_latest_explicit_other_mode_with_valid_saved_files_preserves_existing_leader_receipt(observed_native):
    config,native,receipt,window,effects,reads = observed_native
    missing_current_live(native,'manual')
    native['native_following_readback']['calibration_sha256']['follower']='b'*64
    original = sha(receipt)
    modes = qualifications(config)
    assert modes['leader']['current'] and not modes['manual']['current']
    assert len(reads)==1 and effects==[] and sha(receipt)==original
    assert native['native_calibration_readback']['leader'] is None


@pytest.mark.parametrize('input_mode',['leader',None,'unknown'])
def test_valid_saved_hashes_never_turn_same_or_unknown_missing_live_report_into_qualification(observed_native, input_mode):
    config,native,receipt,window,effects,reads = observed_native
    missing_current_live(native,input_mode)
    modes = qualifications(config)
    assert not modes['leader']['current'] and not modes['manual']['current']
    assert 'live readback is unavailable' in modes['leader']['reason']
    assert modes['leader']['reason_code']=='CURRENT_NATIVE_READBACK_REQUIRED'
    assert len(reads)==1 and effects==[]


def test_unavailable_native_service_reports_both_modes_false_using_one_attempt(observed_native, monkeypatch):
    config,native,receipt,window,effects,reads = observed_native
    def unavailable(_config):
        reads.append('unavailable')
        raise OSError('Inert Studio unavailable')
    monkeypatch.setattr(studio,'native_status',unavailable)
    modes = qualifications(config)
    assert set(modes)=={'leader','manual'} and len(reads)==1 and effects==[]
    assert all(row['current'] is False and 'Inert Studio unavailable' in row['reason'] for row in modes.values())
    assert all(row['reason_code']=='ATTENDED_QUALIFICATION_REQUIRED' for row in modes.values())
