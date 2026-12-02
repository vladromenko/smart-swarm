"""Finite protocol regressions; fixtures never establish physical success."""
from pathlib import Path
import pytest
from smart_swarm.episode import atomic,load,sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_attempts import replace
from smart_swarm.lab_pilot import pilot_cards,pilot_path
from smart_swarm.lab_progress import progress
from smart_swarm.lab_operator import phase_authority


def pilot(config, **changes):
    task = 'component-pilot-1'
    (config['data_root']/'lab').mkdir(parents=True,exist_ok=True)
    state = {'task_id':task,'task_kind':'component_pilot','allocation_id':task,'status':'placement_recording',
             'studio_dataset_id':'fixture-native','preexisting_native_episode_ids':[]}
    state.update(changes)
    atomic(pilot_path(config,task),state)
    return state


def test_component_snapshots_cover_prepare_record_save_observe_review_retained(tmp_path):
    config = {'data_root':tmp_path}
    facade = HomebrainProject(config)
    task = 'component-pilot-1'
    assert facade.snapshot(task)['state']=='prepare'
    state = pilot(config,markers={})
    for _ in range(3):
        value = facade.snapshot(task)
        assert value['state']=='prepared' and value['project_state']['operator']['task_kind']=='component_pilot'
        operator = value['project_state']['operator']
        assert operator['current_phase'] in operator['ordered_phases']
    atomic(tmp_path/'lab'/f'{task}-native-start.json',{'acknowledgement':{}})
    assert facade.snapshot(task)['state']=='record'
    atomic(tmp_path/'lab'/f'{task}-native-finish.json',{'native_episode_id':'native-1'})
    assert facade.snapshot(task)['state']=='save'
    state.update(raw_save={'recording':{'episode_id':'native-1'}},status='placement_recording')
    atomic(pilot_path(config,task),state)
    assert facade.snapshot(task)['state']=='observe'
    state['status']='complete'
    atomic(pilot_path(config,task),state)
    assert facade.snapshot(task)['state']=='review'
    state.update(status='incomplete',reason='writer interrupted')
    atomic(pilot_path(config,task),state)
    assert 'replace_attempt' in facade.snapshot(task)['permitted_actions']
    facade.close()


def test_replacement_preserves_raw_source_group_split_and_is_idempotent(tmp_path):
    config = {'data_root':tmp_path}
    before = pilot(config,status='incomplete',reason='missing marker',raw_save={'recording':{'episode_id':'native-1'}})
    digest = sha(pilot_path(config,'component-pilot-1'))
    first = replace(config,'component-pilot-1',{'reason_code':'technical_invalidity'})
    assert replace(config,'component-pilot-1',{'reason_code':'technical_invalidity'})==first
    card = next(r for r in pilot_cards(config) if r['task_id']==first['attempt_id'])
    assert first['parent_attempt_id']==before['task_id'] and card['split']=='development'
    assert card['source_group_id']==pilot_cards(config)[0]['source_group_id']
    assert sha(pilot_path(config,'component-pilot-1'))==digest
    from smart_swarm.lab_progress import next_task
    assert next_task(config,pilot_cards(config))['task_id']==first['attempt_id']
    counts = progress(config,'component_pilot')
    assert counts['attempts']==1 and counts['saved_raw']==1 and counts['admitted_story']==0
    assert counts['source_groups']['outstanding_replacements']==0
    assert progress(config)['denominators']=={'motor_development':36,'component_pilot':4,'development':24,'study':320,'paired_control':48}


def test_observed_task_failure_is_not_a_replacement_reason(tmp_path):
    config = {'data_root':tmp_path}
    pilot(config,status='complete',observed_outcome='placement_failed',scientific_admission='valid_failed_pilot')
    with pytest.raises(ValueError,match='technical'):
        replace(config,'component-pilot-1',{'reason_code':'technical_invalidity'})
    assert progress(config,'component_pilot')['valid_failures']==1


def test_relocation_has_mobile_authority_with_studio_idle():
    authority = phase_authority('development','relocation')
    assert authority['recorder']=='explorer' and authority['control_target'] is None
    assert authority['permits_observation_with_studio_idle'] and not authority['requires_writer_recording']
    from smart_swarm.lab_operator import observation_fields
    assert 'observed_change' in {r['name'] for r in observation_fields('placement_closed','development','F3')}
    assert 'observed_change' not in {r['name'] for r in observation_fields('insertion_closed','development','F3')}


def test_geometry_capture_change_invalidates_prior_qualification(tmp_path,monkeypatch):
    from smart_swarm import lab_station
    monkeypatch.setattr(lab_station,'homebrain_boot',lambda:'boot-fixture')
    config = {'data_root':tmp_path}
    (tmp_path/'lab').mkdir()
    path = tmp_path/'lab/station-views.json'
    atomic(path,{'geometry':'first'})
    atomic(tmp_path/'lab/station-profile.json',{'distributed_verified':True,'homebrain_boot_id':'boot-fixture',
                                             'geometry_revision':sha(path)})
    assert lab_station.current(config)
    atomic(path,{'geometry':'camera moved'})
    assert not lab_station.current(config)


def test_missing_timing_is_unknown_and_cannot_be_filled_by_annotation(tmp_path,monkeypatch):
    from smart_swarm import lab_pilot_save as saving
    config = {'data_root':tmp_path}
    state = pilot(config,native_episode_id='native-1',raw_save={'recording':{'episode_id':'native-1'},'episode_manifest':'fixture.json'})
    monkeypatch.setattr(saving,'require_saved_native_scene',lambda *_:None)
    monkeypatch.setattr(saving,'native_episode_snapshot',lambda *_:{'episode_id':'native-1'})
    saving.observe(config,state['task_id'],{'outcome':'placement_failed','assistance':'attended_native_motion'})
    after = load(pilot_path(config,state['task_id']))
    assert 'annotation_unix_s' in after['outcome_observation']
    assert 'saved_event_ns' not in after['raw_save'] and after['observed_outcome']=='placement_failed'
    assert 'markers' not in after


def test_assistant_inspection_stays_in_operator_namespace(tmp_path):
    project = HomebrainProject({'data_root':tmp_path})
    result = project.inspect('component-pilot-1','next_action')
    assert result['namespace']=='operator_context_only' and result['value']['action']=='start'
    assert result['source']['freshness']=='current_project_read'
    project.close()


def test_cancel_only_marks_an_owned_job_and_does_not_terminate_processes(tmp_path):
    from smart_swarm.lab_job_control import cancel,status
    config = {'data_root':tmp_path}
    identifier = 'native-motor-0123456789ab'
    directory = tmp_path/'training-runs'/identifier
    directory.mkdir(parents=True)
    assert cancel(config,identifier)['status']=='cancellation_requested'
    assert status(config,identifier)['cancellation_requested']
    with pytest.raises(ValueError,match='Unknown owned'):
        cancel(config,'../unrelated-job')


def test_prepare_creates_existing_native_binding_without_starting_recording(tmp_path,monkeypatch):
    from smart_swarm import lab_pilot
    config = {'data_root':tmp_path}
    (tmp_path/'lab').mkdir()
    calls = []
    def binding(_,*,create=False):
        calls.append(('prepare_dataset',create))
        return {'dataset_id':'fixture-dataset'}
    monkeypatch.setattr(lab_pilot,'native_binding',binding)
    monkeypatch.setattr(lab_pilot,'pilot_readiness',lambda _,input_mode='leader': {'status':'READY_FOR_SO101_PILOT'})
    monkeypatch.setattr(lab_pilot,'native_request',lambda _,endpoint:calls.append(('read_only',endpoint)) or [])
    state = lab_pilot.start(config,'component-pilot-1')
    assert calls==[('prepare_dataset',True),('read_only','/api/episodes/fixture-dataset?include_frames=false')]
    assert state['task_kind']=='component_pilot' and 'markers' not in state
    assert not (tmp_path/'lab/component-pilot-1-native-start.json').exists()


def test_story_save_without_marker_counts_raw_and_preserves_source_bytes(tmp_path,monkeypatch):
    from smart_swarm import lab_pilot_save as saving
    config = {'data_root':tmp_path,'studio_project':tmp_path/'native-studio'}
    source = config['studio_project']/'data/fixture-dataset/episodes/native-1'
    source.mkdir(parents=True)
    (source/'frames.jsonl').write_text('{"technical_fixture":true}\n')
    metadata = {'status':'complete','frames':1,'last_timestamp_ns':123,
                'dataset_id':'fixture-dataset','session_id':'session-current'}
    atomic(source/'episode.json',metadata)
    state = {'card':{'story_id':'story-fixture','source_group_id':'g','split':'development'},'markers':{},
             'studio_dataset_id':'fixture-dataset','preexisting_native_episode_ids':[],'status':'incomplete'}
    trial = tmp_path/'physical-stories/story-fixture/trial.json'
    trial.parent.mkdir(parents=True)
    atomic(trial,state)
    (tmp_path/'lab').mkdir()
    atomic(tmp_path/'lab/story-fixture-native-start.json',{'dataset_id':'fixture-dataset',
          'acknowledgement':{'session_id':'session-current'}})
    atomic(tmp_path/'lab/story-fixture-native-finish.json',{'native_episode_id':'native-1'})
    monkeypatch.setattr(saving,'native_request',lambda *_:[{'id':'native-1','storage':'episodes','metadata':metadata}])
    before = sha(source/'frames.jsonl')
    assert saving.refresh(config,'story-fixture',path=trial)['status']=='saved'
    assert progress(config,'development')['saved_raw']==1
    assert load(trial)['markers']=={} and sha(source/'frames.jsonl')==before


def test_consumed_held_out_decision_is_not_offered_an_outcome_retry(tmp_path):
    from smart_swarm.study_collection import prepare_study
    from smart_swarm.lab_domain import phase
    config = {'data_root':tmp_path}
    card = next(c for c in prepare_study(config)['cards'] if c['split']=='test')
    trial = tmp_path/'physical-stories'/card['story_id']/'trial.json'
    trial.parent.mkdir(parents=True)
    atomic(trial,{'card':card,'status':'incomplete','markers':{},'decision':{'sealed':True},'reason':'Reveal unavailable'})
    assert 'replace_attempt' not in phase(config,card['story_id'])[1]
    with pytest.raises(ValueError,match='consumed held-out'):
        replace(config,card['story_id'],{'reason_code':'technical_invalidity'})
    counts = progress(config,'study')
    assert counts['source_groups']['consumed_test_deficits']==1
    assert counts['source_groups']['outstanding_replacements']==0


def test_unreadable_native_ack_is_unknown_before_any_retry(tmp_path,monkeypatch):
    import json
    from smart_swarm import lab_worker
    payload,result = tmp_path/'request.json',tmp_path/'result.json'
    atomic(payload,{'config':{'data_root':str(tmp_path)},'request':{'action':'start_recording'}})
    def uncertain(*_):
        raise json.JSONDecodeError('Native response lost','',0)
    monkeypatch.setattr(lab_worker,'execute',uncertain)
    monkeypatch.setattr(lab_worker.sys,'argv',['worker',str(payload),str(result)])
    lab_worker.main()
    assert load(result)['status']=='unknown'
