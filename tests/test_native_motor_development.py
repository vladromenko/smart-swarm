"""Productive native motor intake boundary; inert fixtures never drive or record hardware."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from smart_swarm import lab_motor, lab_pilot, lab_actions, lab_pilot_save, native_motor_intake as intake
from smart_swarm.episode import atomic,load,sha
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_progress import next_task,progress
from test_component_pilot_mode import qualified_leader


def test_frozen_plan_separates_source_groups_splits_and_prospective_evaluation(tmp_path):
    cfg={'data_root':tmp_path}
    record=lab_motor.plan(cfg)
    assert len(record['groups'])==13 and len(record['prospective_evaluation'])==10
    cards=lab_motor.cards(cfg)
    assert next_task(cfg,cards)['coverage_gap']=='Native motor demonstration collection'
    assert sum(row['split']=='train' for row in cards)==30
    assert sum(row['split']=='validation' for row in cards)==6
    assert all(row['split']!='test' for row in cards)
    frozen=tmp_path/'collection-plans'/f'{lab_motor.PLAN}.json'
    before=sha(frozen)
    assert lab_motor.plan(cfg)==record and sha(frozen)==before
    changed=deepcopy(record);changed['groups'][0]['split']='validation';atomic(frozen,changed)
    with pytest.raises(ValueError,match='frozen'):
        lab_motor.plan(cfg)


def test_productive_task_uses_existing_native_leader_preparation_without_recording(qualified_leader):
    cfg,native,receipt,window,calls=qualified_leader
    task='motor-train-g02-t01'
    state=lab_pilot.start(cfg,task,{'input_mode':'leader'})
    assert state['input_mode']=='leader' and state['source_group_id']=='motor-train-g02'
    assert state['task_kind']=='motor_demonstration' and state['split']=='train'
    project=HomebrainProject(cfg)
    try:
        snapshot=project.snapshot(task)
        operator=snapshot['project_state']['operator']
        assert operator['task_kind']=='motor_demonstration'
        assert operator['phase_authority']['control_target']=='so101'
        assert len(operator['participants'])==1 and operator['participants'][0]['robot_id']=='so101'
        assert snapshot['project_state']['input_mode_bound'] and snapshot['native_ids']['studio_dataset_id']
        assert 'start_recording' in snapshot['permitted_actions']
        assert operator['instructions']['recording_card']['language']=='ru'
        import jsonschema
        jsonschema.validate(snapshot,load(Path('schemas/homebrain.lab.v1/SessionSnapshot.schema.json')))
        jsonschema.validate(project.task_card(task),load(Path('schemas/homebrain.lab.v1/TaskCard.schema.json')))
        jsonschema.validate(progress(cfg,'motor_development'),load(Path('schemas/homebrain.lab.v1/Progress.schema.json')))
        assert not any(path=='/api/record/start' for path,_ in calls)
    finally:
        project.close()


def completed_state(cfg,task,episode='ep_inert'):
    value={'task_id':task,'task_kind':'motor_demonstration','status':'complete',
        'studio_dataset_id':'ds_fixture','native_episode_id':episode,'input_mode':'leader',
        'source_group_id':task.rsplit('-t',1)[0],'split':'train','observed_outcome':'placement_succeeded',
        'raw_save':{'recording':{'episode_id':episode}},
        'outcome_observation':{'outcome':'placement_succeeded','assistance':'attended_native_motion'}}
    path=lab_pilot.pilot_path(cfg,task);path.parent.mkdir(parents=True,exist_ok=True);atomic(path,value)
    return path


def test_review_keeps_next_attempt_available_without_export_between_takes(tmp_path,monkeypatch):
    cfg={'data_root':tmp_path,'studio_project':tmp_path/'studio'}
    task='motor-train-g02-t01';path=completed_state(cfg,task)
    check=Mock(return_value={'episode_id':'ep_inert'})
    monkeypatch.setattr('smart_swarm.studio.native_episode_snapshot',check)
    monkeypatch.setattr(lab_pilot_save,'consume_export',Mock(side_effect=AssertionError('No batch export during raw review')))
    result=lab_actions.execute(cfg,{'target_id':task,'action':'review_pilot','arguments':{}})
    assert result['status']=='raw_save_verified_pending_batch' and not result['motor_training_eligible']
    check.assert_called_once()
    assert load(path)['scientific_admission']=='not_a_scientific_story'
    assert next_task(cfg,lab_motor.cards(cfg))['task_id']=='motor-train-g02-t02'


def test_explicit_block_review_exports_each_dataset_once(tmp_path,monkeypatch):
    cfg={'data_root':tmp_path,'studio_project':tmp_path/'studio'}
    for i in (1,2):
        p=completed_state(cfg,f'motor-train-g02-t{i:02d}',f'ep_fixture{i}')
        x=load(p);x['technical_integrity']={'scope':'inert fixture'};atomic(p,x)
    export=Mock(return_value={'status':'verified','path':str(tmp_path/'export')})
    monkeypatch.setattr(lab_pilot_save,'consume_export',export)
    monkeypatch.setattr('smart_swarm.physical_motor_prefix.export_storage_digest',lambda _: 'fixture-storage')
    admit=Mock(return_value={'status':'admitted_motor_development'})
    monkeypatch.setattr(lab_motor,'admit_saved',admit)
    result=lab_motor.review_block(cfg)
    assert export.call_count==1 and admit.call_count==2 and not result['training_launched']


@pytest.fixture
def native_source(tmp_path,monkeypatch):
    cfg={'data_root':tmp_path/'swarm','studio_project':tmp_path/'studio'}
    dataset,episode='ds_fixture','ep_fixture'
    folder=cfg['studio_project']/'data'/dataset/'episodes'/episode;folder.mkdir(parents=True)
    observed=[{'frame_id':i,'observation.state':[float(i),0.,0.,0.,0.,float(i)]} for i in range(30)]
    (folder/'frames.jsonl').write_text(''.join(__import__('json').dumps(row)+'\n' for row in observed))
    metadata={'frames':30,'source':'hardware','status':'complete','test_only':False,'task':'Place a cube','recording_protocol':'standard'}
    atomic(folder/'episode.json',metadata)
    binding={'source':'hardware','technical_only':False,'camera_keys':['observation.images.wrist','observation.images.top'],
        'live_calibration_snapshot_hashes':{'leader':'leader','follower':'follower'},'input_mode':'leader',
        'source_frame_manifest_sha256':sha(folder/'frames.jsonl')}
    monkeypatch.setattr(intake,'validate_source',lambda *_: (folder,metadata,{'frames':30},binding,observed))
    review={'outcome':'placement_succeeded','assistance':'unknown','source_group_id':'motor-train-g01','split':'train',
        'reset_id':'manual-reset-1','reviewer':'Codex saved-camera review','evidence':['inert_fixture_only'],
        'original_intent':'ordinary_human_demonstration'}
    return cfg,dataset,episode,folder,review


def test_unknown_assistance_retains_success_without_training_then_new_receipt_admits(native_source):
    cfg,dataset,episode,folder,review=native_source
    pending=intake.register(cfg,intake.review_episode(cfg,dataset,episode,folder,review))
    assert pending['status']=='retained_pending_annotation' and not pending['motor_training_eligible']
    before=sha(Path(pending['receipt']))
    reviewed={**review,'assistance':'attended_native_motion','reviewer':'explicit factual operator annotation'}
    admitted=intake.register(cfg,intake.review_episode(cfg,dataset,episode,folder,reviewed))
    assert admitted['motor_training_eligible'] and not admitted['scientific_story_eligible']
    assert before==sha(Path(pending['receipt'])) and admitted['receipt']!=pending['receipt']
    assert len(intake.inventory(cfg)[0])==1
    assert len(lab_motor.states(cfg))==1 and lab_motor.imported_state(cfg,'motor-train-g01-t01')['imported_ordinary_reference']


def test_admission_flag_cannot_be_flipped_past_unknown_assistance(native_source):
    cfg,dataset,episode,folder,review=native_source
    pending=intake.review_episode(cfg,dataset,episode,folder,review)
    record={k:v for k,v in pending.items() if k not in ('receipt','sha256')}
    record['motor_training_eligible']=True
    forged=intake.write_receipt(cfg,record);intake.register(cfg,forged)
    with pytest.raises(ValueError,match='inconsistent'):
        intake.inventory(cfg)


def test_source_group_cannot_cross_splits_and_source_edits_invalidate_receipt(native_source):
    cfg,dataset,episode,folder,review=native_source
    first=intake.register(cfg,intake.review_episode(cfg,dataset,episode,folder,review))
    other=intake.review_episode(cfg,dataset,episode,folder,{**review,'split':'validation'})
    with pytest.raises(ValueError,match='frozen group or split'):
        intake.register(cfg,other)
    (folder/'frames.jsonl').write_text('changed')
    with pytest.raises(ValueError,match='source changed'):
        intake.records(cfg)


def test_stationary_measurements_never_become_successful_motor_examples():
    assert not intake.movement([{'observation.state':[0.]*6}]*30)['nonstationary']


def test_group_definition_does_not_invent_new_layouts_or_observed_resets(tmp_path):
    from smart_swarm.lab_motor import group_definition,plan
    config = {'data_root':tmp_path}
    original = plan(config)
    plan_path = tmp_path/'collection-plans/so101-native-motor-development-v1.json'
    frozen_bytes = plan_path.read_bytes()
    review = {'source_group_id':'motor-train-g02','split':'train','reset_id':'native-session-reference'}
    observed = [{'cameras':{'top':{'path':'images/top/1.png','sha256':'a'*64,'timestamp_ns':1}}}]
    actual = group_definition(config,review,observed)
    assert actual['protocol']['unit']=='reset_session_block_in_one_fixed_scene'
    assert actual['layout_generalization_claim'] is False
    assert actual['independent_physical_reset_confirmed'] is False
    assert actual['initial_camera_frames']==observed[0]['cameras']
    assert plan(config)==original and plan_path.read_bytes()==frozen_bytes


def test_reset_annotation_inherits_group_without_redefining_it(tmp_path,monkeypatch):
    from smart_swarm.lab_motor_reset import observe,group_reset
    from smart_swarm import lab_pilot_save
    from smart_swarm.episode import atomic
    config = {'data_root':tmp_path}
    monkeypatch.setattr(lab_pilot_save,'observe',lambda *args:{'status':'observed'})
    (tmp_path/'lab').mkdir()
    for number in (1,2):
        task = f'motor-train-g02-t{number:02d}'
        atomic(tmp_path/'lab'/f'{task}.json',{'native_episode_id':f'ep_{number}',
            'studio_dataset_id':'ds_fixture','raw_save':{'recording':{'ledger_sha256':str(number)}}})
    first = observe(config,'motor-train-g02-t01',{'reset_group':'independent_manual_reset_before_group'})
    second = observe(config,'motor-train-g02-t02',{'reset_group':'same_existing_group'})
    assert first['group_reset']['independent_physical_reset_confirmed']
    assert second['group_reset']['sha256']==first['group_reset']['sha256']
    assert group_reset(config,'motor-validation-g01')['independent_physical_reset_confirmed'] is False
    assert second['group_reset_observation']['native_episode_id']=='ep_2'


def test_new_motor_admission_requires_factual_group_reset_but_not_legacy():
    from smart_swarm.native_motor_intake import reset_eligible
    assert reset_eligible({'original_intent':'ordinary_human_demonstration'},None)
    assert not reset_eligible({'original_intent':'motor_development'},None)
    assert reset_eligible({'original_intent':'motor_development'},{'independent_physical_reset_confirmed':True})
