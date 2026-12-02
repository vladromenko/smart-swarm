"""SO101 setup guidance stays independent of mobile availability and explicit about physical checks."""
from smart_swarm.episode import atomic,load,sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_domain import attended_begin
from smart_swarm.physical_story_source import homebrain_boot


def test_setup_advances_only_with_bound_views_and_recorded_attended_check(tmp_path,monkeypatch):
    from smart_swarm import studio,attended_so101
    config={'data_root':tmp_path}
    project=HomebrainProject(config)
    first=project.snapshot('station-setup')
    assert first['project_state']['operator']['recommended_action']['action']=='capture_station'
    assert first['project_state']['operator']['phase_authority']['control_target'] is None
    views=tmp_path/'lab/station-views.json'
    atomic(views,{'scope':'technical unit fixture'})
    assert project.snapshot('station-setup')['project_state']['operator']['recommended_action']['action']=='begin_attended_check'
    monkeypatch.setattr(studio,'native_status',lambda _: {'fixture':True})
    monkeypatch.setattr(attended_so101,'idle_hardware_snapshot',lambda status,input_mode='leader':status)
    monkeypatch.setattr(attended_so101,'attended_status',lambda *args:{'current':True})
    attended_begin(config)
    window=load(tmp_path/'lab/attended-window.json')
    assert project.snapshot('station-setup')['project_state']['operator']['phase_authority']['control_target']=='so101'
    receipt=tmp_path/'so101-pilot/attended-preflight.json'
    receipt.parent.mkdir(exist_ok=True)
    atomic(receipt,{**window,'homebrain_boot_id':homebrain_boot(),'operator_confirmed_framing_tracking_and_stop':True})
    final=project.snapshot('station-setup')['project_state']['operator']
    assert final['next_eligible_task']['task_id']=='component-pilot-1'
    assert final['phase_authority']['control_target'] is None
    atomic(views,{'scope':'changed camera framing'})
    assert project.snapshot('station-setup')['project_state']['operator']['next_eligible_task']['task_id'] is None
    project.close()


def test_station_framing_is_available_when_mobile_service_is_offline(tmp_path,monkeypatch):
    from smart_swarm import lab_station
    config={'data_root':tmp_path}
    monkeypatch.setattr(lab_station,'capture_framing',lambda _: {'technical_only':True})
    def offline(_):
        raise OSError('Native mobile service unavailable')
    monkeypatch.setattr(lab_station,'native_team_status',offline)
    result=lab_station.capture(config)
    assert result['views']['studio']['technical_only']
    assert result['views']['mobile']['available'] is False
    assert result['views']['mobile']['distributed_verified'] is False
