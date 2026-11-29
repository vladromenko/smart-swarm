"""Offline mobile infrastructure cannot grant authority or strand the independent pilot."""
from smart_swarm.episode import atomic,sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_cards import revision
from smart_swarm.lab_facade import ProjectFacade
from smart_swarm.lab_readiness import inspect


def test_mobile_readiness_failure_preserves_component_status(monkeypatch):
    monkeypatch.setattr('smart_swarm.lab_readiness.pilot_readiness',lambda _:{'status':'SOFTWARE_READY_AWAITING_ATTENDED_CHECK'})
    def offline(_):
        raise OSError('Mobile owner is offline after reboot')
    monkeypatch.setattr('smart_swarm.lab_readiness.story_readiness',offline)
    result=inspect({})
    assert result['component']['status']=='SOFTWARE_READY_AWAITING_ATTENDED_CHECK'
    assert result['distributed']['ready_for_native_lease_check'] is False
    assert result['distributed']['blocking_issues'][0]['code']=='DISTRIBUTED_UNAVAILABLE'


def test_unknown_readonly_refresh_is_cleared_without_asserting_success(tmp_path):
    config={'data_root':tmp_path};facade=ProjectFacade(config)
    request={'project_id':'smart-swarm','session_id':'station-setup','target_id':'station-setup',
             'action':'readiness','arguments':{},'expected_revision':revision(config,'station-setup'),
             'idempotency_key':'interrupted-readonly-refresh'}
    result,_=facade.store.reserve(request,request['expected_revision']);facade.reconcile()
    recovered=facade.reconcile_operation(result['operation_id'])
    assert recovered['status']=='unknown'
    assert recovered['native_acknowledgement']['reconciled'] is True
    assert recovered['native_acknowledgement']['original_effect']=='not_asserted'
    assert not facade.store.interrupted(('unknown',))
    assert facade.action(request)['operation_id']==result['operation_id']
    facade.close()


def test_previous_boot_window_cannot_authorize_control(tmp_path):
    config={'data_root':tmp_path};project=HomebrainProject(config)
    views=tmp_path/'lab/station-views.json';atomic(views,{'technical_only':True})
    atomic(tmp_path/'lab/attended-window.json',{'station_views_sha256':sha(views),'homebrain_boot_id':'previous-boot'})
    snapshot=project.snapshot('station-setup')
    assert snapshot['project_state']['operator']['phase_authority']['control_target'] is None
    assert snapshot['project_state']['operator']['recommended_action']['action']=='begin_attended_check'
    assert 'confirm_attended_check' not in snapshot['permitted_actions']
    project.close()
