"""Technical native fixtures never establish attended physical qualification."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from smart_swarm import attended_so101 as attended,lab_actions,lab_domain,studio,so101_modes
from smart_swarm.episode import atomic,load
from smart_swarm.physical_motor_dataset import check_segments,CAMERA_KEYS
from smart_swarm.contract import ProtocolError


@pytest.fixture(autouse=True)
def no_native_network(monkeypatch):
    def blocked(*args,**kwargs):raise AssertionError('Outbound native access is blocked in this technical fixture')
    monkeypatch.setattr(studio,'native_request',blocked)


def snapshots():
    before={**dict.fromkeys(attended.FLAGS,False),'inventory_present':dict.fromkeys(attended.DEVICES,True),
        'native_device_identities':{key:'/dev/'+key for key in attended.DEVICES},
        'native_camera_preview':{key:{'fresh':True} for key in attended.CAMERAS},
        'native_stop_generation':1,'native_stop_state':{'teleoperation':'devices_closed'},
        'native_calibration_readback':{'leader':None,'follower':True},
        'native_calibration_readback_monotonic_ns':{'leader':None,'follower':50},
        'native_following_readback':{'state':'stopped','phase':'manual','input_mode':'manual','source':'hardware',
            'last_sample_ns':70,'samples':10,'error':None,'stop_errors':[],
            'calibration_sha256':{'leader':None,'follower':'b'*64}}}
    before['inventory_present']['leader']=False;before['native_device_identities']['leader']=None
    after=deepcopy(before)
    after.update(native_stop_generation=2,native_calibration_readback_monotonic_ns={'leader':None,'follower':120})
    after['native_following_readback'].update(last_sample_ns=190,manual_command_evidence={
        'applied_arm_samples':2,'applied_gripper_samples':1,'last_applied_arm_ns':150,'last_applied_gripper_ns':180})
    return before,after


def test_manual_requires_follower_and_new_arm_and_gripper_commands_without_leader():
    before,after=snapshots()
    attended.verify_window(before,after,100,200,'manual')
    with pytest.raises(ProtocolError,match='arm devices'):
        attended.idle_hardware_snapshot(before,'leader')
    after['native_following_readback']['manual_command_evidence']['applied_gripper_samples']=0
    with pytest.raises(ValueError,match='gripper jog'):
        attended.verify_window(before,after,100,200,'manual')


def test_previous_leader_or_previous_window_commands_cannot_qualify_manual():
    before,after=snapshots()
    after['native_following_readback']['input_mode']='leader'
    with pytest.raises(ValueError,match='successful native manual'):
        attended.verify_window(before,after,100,200,'manual')
    after['native_following_readback']['input_mode']='manual'
    after['native_following_readback']['manual_command_evidence']['last_applied_arm_ns']=50
    with pytest.raises(ValueError,match='new native applied arm'):
        attended.verify_window(before,after,100,200,'manual')


def test_manual_window_and_receipt_are_current_boot_mode_specific_and_preserve_leader(tmp_path,monkeypatch):
    before,after=snapshots();config={'data_root':tmp_path}
    (tmp_path/'lab').mkdir()
    atomic(tmp_path/'lab/station-views.json',{'scope':'technical setup view fixture'})
    legacy=attended.receipt_path(config);legacy.parent.mkdir();atomic(legacy,{'historical_leader_receipt':'preserved'})
    legacy_bytes=legacy.read_bytes();clock=iter((100,200));readings=iter((before,after))
    monkeypatch.setattr(studio,'native_status',lambda _:next(readings))
    monkeypatch.setattr(lab_domain,'time',SimpleNamespace(monotonic_ns=lambda:next(clock),time=lambda:10))
    monkeypatch.setattr('smart_swarm.physical_story_source.homebrain_boot',lambda:'fixture-boot')
    lab_domain.attended_begin(config,{'input_mode':'manual'})
    with pytest.raises(ValueError,match='input mode changed'):
        lab_domain.attended_finish(config,{'framing_tracking_stop_confirmed':True})
    result=lab_domain.attended_finish(config,{'framing_tracking_stop_confirmed':True,'input_mode':'manual'})
    assert result['input_mode']=='manual' and legacy.read_bytes()==legacy_bytes
    record=load(attended.receipt_path(config,'manual'))
    assert record['input_mode']=='manual' and attended.attended_status(config,after,'manual')['current']
    monkeypatch.setattr('smart_swarm.physical_story_source.homebrain_boot',lambda:'new-fixture-boot')
    assert not attended.attended_status(config,after,'manual')['current']


def test_manual_recording_requires_its_own_check_and_matching_active_native_mode(tmp_path,monkeypatch):
    config={'data_root':tmp_path};calls=[]
    status={'teleoperation_active':True,'native_stop_generation':4,'native_following_readback':{'input_mode':'leader'}}
    monkeypatch.setattr(studio,'native_status',lambda _:status)
    monkeypatch.setattr(attended,'attended_status',lambda *args:{'current':False})
    monkeypatch.setattr(studio,'native_request',lambda _,path,body=None:calls.append((path,body)) or {'session_id':'technical'})
    with pytest.raises(ValueError,match='differs'):
        lab_actions.native_start(config,'pilot','dataset',{}, {'explicit_user_start':True,'input_mode':'manual'})
    status['native_following_readback']['input_mode']='manual'
    with pytest.raises(ValueError,match='attended SO101 manual'):
        lab_actions.native_start(config,'pilot','dataset',{}, {'explicit_user_start':True,'input_mode':'manual'})
    assert not calls
    monkeypatch.setattr(attended,'attended_status',lambda *args:{'current':True})
    lab_actions.native_start(config,'pilot','dataset',{}, {'explicit_user_start':True,'input_mode':'manual'})
    assert calls[0][1]['input_mode']=='manual' and calls[0][1]['expected_stop_generation']==4
    assert load(tmp_path/'lab/pilot-native-start.json')['input_mode']=='manual'


def test_manual_calibration_provenance_stays_follower_only_and_corpus_remains_physical():
    episode={'input_mode':'manual','provenance':{'input_mode':'manual','live_calibration':{
        'follower':{'verified_live':True,'snapshot_sha256':'follower-hash'}}}}
    assert studio.recorded_calibration(episode,{'calibration':{'files':{'follower':{'sha256':'follower-hash'}}}})=={'follower':'follower-hash'}
    binding={'input_mode':'manual','source':'hardware','technical_only':False,'camera_keys':list(CAMERA_KEYS),
             'live_calibration_snapshot_hashes':{'follower':'follower-hash'},'source_frame_manifest_sha256':'raw-identity'}
    segment={'native_export':binding,'split':'train','sample_count':30,'outcome':'placement_succeeded','scene_group_id':'group'}
    check_segments([segment],technical=False)
    binding['input_mode']='leader'
    with pytest.raises(ValueError,match='mode-required'):
        check_segments([segment],technical=False)
    episode['provenance']['input_mode']='leader'
    with pytest.raises(ValueError,match='provenance disagrees'):so101_modes.episode_mode(episode)


def test_operator_manual_requirements_remain_explicit_and_unqualified(tmp_path):
    from smart_swarm.lab_api import HomebrainProject
    config={'data_root':tmp_path};(tmp_path/'lab').mkdir()
    atomic(tmp_path/'lab/attended-window.json',{'input_mode':'manual','homebrain_boot_id':'previous-boot'})
    project=HomebrainProject(config)
    operator=project.snapshot('station-setup')['project_state']['operator']
    assert operator['input_mode']['required_calibration_arms']==['follower']
    assert operator['phase_authority']['control_target'] is None
    assert not attended.attended_status(config,snapshots()[1],'manual')['current']
    project.close()
