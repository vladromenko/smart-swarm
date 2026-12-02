"""Unknown native effects stay unasserted and never cause a repeated Start."""
from smart_swarm.episode import atomic,load
from smart_swarm.lab_facade import ProjectFacade
from smart_swarm.lab_cards import revision
from smart_swarm.lab_pilot import pilot_path


def unknown(config,facade):
    task='component-pilot-1'
    atomic(pilot_path(config,task),{'task_id':task,'task_kind':'component_pilot','status':'placement_recording',
          'studio_dataset_id':'fixture-dataset','preexisting_native_episode_ids':[]})
    request={'project_id':'smart-swarm','session_id':task,'target_id':task,'action':'start_recording',
        'arguments':{'explicit_user_start':True},'expected_revision':revision(config,task),'idempotency_key':'lost-native-start'}
    saved,_=facade.store.reserve(request,request['expected_revision'])
    facade.reconcile()
    return saved['operation_id'],request


def test_idle_unknown_is_retained_without_asserting_original_effect(tmp_path,monkeypatch):
    config={'data_root':tmp_path}
    facade=ProjectFacade(config)
    identifier,request=unknown(config,facade)
    flags=('recording_active','teleoperation_active','policy_active','native_arm_hardware_open','native_stop_check_required')
    monkeypatch.setattr('smart_swarm.studio.native_status',lambda _:dict.fromkeys(flags,False))
    monkeypatch.setattr('smart_swarm.lab_pilot_save.refresh',lambda *_: {'status':'pending'})
    result=facade.reconcile_operation(identifier)
    assert result['status']=='unknown' and result['native_acknowledgement']['reconciled']
    assert result['native_acknowledgement']['original_effect']=='not_asserted'
    assert not facade.store.interrupted(('unknown',))
    assert load(pilot_path(config,'component-pilot-1'))['status']=='incomplete'
    assert facade.action(request)['operation_id']==identifier
    assert not (tmp_path/'lab/component-pilot-1-native-start.json').exists()
    facade.close()


def test_unknown_cannot_be_cleared_while_native_owner_is_active(tmp_path,monkeypatch):
    config={'data_root':tmp_path}
    facade=ProjectFacade(config)
    identifier,_=unknown(config,facade)
    monkeypatch.setattr('smart_swarm.studio.native_status',lambda _:{'recording_active':True})
    assert facade.reconcile_operation(identifier)['status']=='unknown'
    assert facade.store.interrupted(('unknown',))
    assert load(pilot_path(config,'component-pilot-1'))['status']=='placement_recording'
    facade.close()
