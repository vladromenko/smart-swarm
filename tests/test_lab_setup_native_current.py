"""Saved setup receipts cannot hide a fresh native restart or calibration invalidation."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from smart_swarm import attended_so101 as attended,lab_setup,lab_domain,studio
from smart_swarm.episode import atomic,load,sha
from smart_swarm.physical_story_source import homebrain_boot


def qualification(config,mode):
    root=config['data_root'];(root/'lab').mkdir()
    views=root/'lab/station-views.json';atomic(views,{'scope':'technical fixture only'})
    devices=attended.DEVICES
    before={**dict.fromkeys(attended.FLAGS,False),'inventory_present':dict.fromkeys(devices,True),
        'native_device_identities':{key:'/dev/'+key for key in devices},
        'native_camera_preview':{key:{'fresh':True} for key in attended.CAMERAS},
        'native_stop_generation':1,'native_stop_state':{'teleoperation':'devices_closed'},
        'native_calibration_readback':{'leader':True,'follower':True},
        'native_calibration_readback_monotonic_ns':{'leader':50,'follower':51},
        'native_following_readback':{'state':'stopped','phase':'manual' if mode=='manual' else 'following','input_mode':mode,
            'source':'hardware','last_sample_ns':70,'samples':10,'error':None,'stop_errors':[],
            'calibration_sha256':{'leader':'a'*64,'follower':'b'*64}}}
    after=deepcopy(before);after.update(native_stop_generation=2,native_calibration_readback_monotonic_ns={'leader':120,'follower':121})
    after['native_following_readback'].update(last_sample_ns=190,manual_command_evidence={
        'applied_arm_samples':2,'applied_gripper_samples':1,'last_applied_arm_ns':150,'last_applied_gripper_ns':180})
    window={'input_mode':mode,'before':before,'station_views_sha256':sha(views),'homebrain_boot_id':homebrain_boot(),'started_monotonic_ns':100}
    atomic(root/'lab/attended-window.json',window)
    receipt=attended.receipt_path(config,mode);receipt.parent.mkdir()
    atomic(receipt,{**window,'schema':attended.SCHEMA,'after':after,'finished_monotonic_ns':200,
                    'operator_confirmed_framing_tracking_and_stop':True})
    return after,receipt


@pytest.mark.parametrize('mode',['manual','leader'])
@pytest.mark.parametrize('change',['native_restart','calibration_changed'])
def test_current_native_invalidation_requires_a_clean_window_without_rewriting_receipt(tmp_path,monkeypatch,mode,change):
    config={'data_root':tmp_path};current,receipt=qualification(config,mode)
    monkeypatch.setattr(studio,'native_status',lambda _:current)
    assert lab_setup.completed(config)
    original=receipt.read_bytes()
    if change=='native_restart':
        current['native_stop_generation']=0
        current['native_calibration_readback']['follower']=None
        current['native_following_readback']['calibration_sha256']['follower']=None
    else:current['native_following_readback']['calibration_sha256']['follower']='c'*64
    assert not lab_setup.completed(config)
    stale=lab_setup.present(config,{})
    assert stale['recommended_action']=='begin_attended_check'
    assert not stale['control_preparation_allowed'] and 'confirm_attended_check' not in stale['allowed_actions']
    assert 'check is recorded' not in stale['instruction']
    monkeypatch.setattr(lab_domain,'time',SimpleNamespace(monotonic_ns=lambda:300))
    lab_domain.attended_begin(config,{'input_mode':mode})
    fresh=lab_setup.present(config,{})
    assert fresh['control_preparation_allowed'] and 'confirm_attended_check' in fresh['allowed_actions']
    assert not fresh['component_ready_to_prepare'] and receipt.read_bytes()==original


def test_native_unavailability_never_reuses_a_saved_check(tmp_path,monkeypatch):
    config={'data_root':tmp_path};current,receipt=qualification(config,'manual')
    original=receipt.read_bytes()
    def unavailable(_):raise OSError('Fixture Studio restarted and is unavailable')
    monkeypatch.setattr(studio,'native_status',unavailable)
    assert not lab_setup.completed(config)
    assert lab_setup.present(config,{})['recommended_action']=='begin_attended_check'
    assert receipt.read_bytes()==original
