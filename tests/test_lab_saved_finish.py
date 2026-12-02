"""Synthetic native auto-save proof is separate from movement, actor and admission evidence."""
from copy import deepcopy
from unittest.mock import Mock
import pytest
from smart_swarm import lab_actions
from smart_swarm.episode import atomic, load, sha
from test_lab_pilot_save_binding import pilot, episode, DATASET, SESSION, TASK


@pytest.fixture
def autosaved(pilot,monkeypatch):
    config,path=pilot
    state=load(path)
    state.update(input_mode='leader',scientific_admission='pending_attended_qualification',motor_training_eligible=False)
    atomic(path,state)
    row=episode(config,'ep_current',SESSION)
    raw={'active':False,'state':'stopped','hardware_open':False,'dataset_id':DATASET,
         'session_id':SESSION,'episode_id':row['id'],'last_episode':{'episode_id':row['id'],'status':'complete'}}
    rows=[row]
    def request(_config,endpoint,body=None):
        assert body is None,'Autosave reconciliation must never issue a native write'
        return {'recording':deepcopy(raw)} if endpoint=='/api/status' else deepcopy(rows)
    native=Mock(side_effect=request)
    monkeypatch.setattr('smart_swarm.studio.native_request',native)
    return config,path,raw,rows,native


def test_autosaved_finish_is_read_only_idempotent_and_preserves_source_and_pending_admission(autosaved):
    config,path,raw,rows,native=autosaved
    manifest=config['studio_project']/'data'/DATASET/'episodes'/raw['episode_id']/'episode.json'
    before={entry:sha(entry) for entry in (path,manifest,manifest.parent/'frames.jsonl')}
    result=lab_actions.native_record(config,TASK,'finish_recording',{})
    assert result['status']=='already_saved' and result['native_request_sent'] is False
    assert result['dataset_id']==DATASET and result['session_id']==SESSION and result['episode_id']=='ep_current'
    finish=path.parent/f'{TASK}-native-finish.json'
    digest=sha(finish)
    assert lab_actions.native_record(config,TASK,'finish_recording',{})==result and sha(finish)==digest
    assert {entry:sha(entry) for entry in before}==before
    assert load(path)['scientific_admission']=='pending_attended_qualification'
    assert load(path)['motor_training_eligible'] is False
    assert not {'actor','outcome','scientific_admission'} & result.keys()
    assert [call.args[1] for call in native.call_args_list]==[
        '/api/status',f'/api/episodes/{DATASET}?include_frames=false']*2


@pytest.mark.parametrize('action',['finish_recording','stop_recording'])
@pytest.mark.parametrize('field,value',[('session_id','foreign-same-dataset-session'),('dataset_id','ds_bbbbbbbbbbbbbbbb')])
@pytest.mark.parametrize('active',[False,True])
def test_foreign_active_or_inactive_writer_never_receives_finish_or_stop(autosaved,action,field,value,active):
    config,path,raw,rows,native=autosaved
    raw.update(active=active,state='recording' if active else 'stopped',hardware_open=active)
    raw[field]=value
    with pytest.raises(ValueError,match='Start session'):
        lab_actions.native_record(config,TASK,action,{'explicit_user_stop':True} if action=='stop_recording' else {})
    assert [call.args[1] for call in native.call_args_list]==['/api/status']
    assert not (path.parent/f'{TASK}-native-finish.json').exists()


@pytest.mark.parametrize('failure',['missing_start','wrong_start_dataset','missing_start_session','wrong_current_session',
    'quarantine','incomplete','wrong_catalog_dataset','wrong_catalog_session','preexisting','ambiguous',
    'changed_manifest','changed_ledger','wrong_input_mode','hardware_open','saving','stop_error','last_episode_conflict'])
def test_autosaved_finish_rejects_missing_foreign_partial_ambiguous_or_changed_proof(autosaved,failure):
    config,path,raw,rows,native=autosaved
    opened=path.parent/f'{TASK}-native-start.json'
    manifest=config['studio_project']/'data'/DATASET/'episodes'/raw['episode_id']/'episode.json'
    if failure=='missing_start':opened.unlink()
    if failure=='wrong_start_dataset':atomic(opened,{'dataset_id':'ds_other','acknowledgement':{'session_id':SESSION}})
    if failure=='missing_start_session':atomic(opened,{'dataset_id':DATASET,'acknowledgement':{}})
    if failure=='wrong_current_session':raw['session_id']='another-session'
    if failure=='quarantine':rows[0]['storage']='quarantine'
    if failure=='incomplete':rows[0]['metadata']['status']='incomplete'
    if failure=='wrong_catalog_dataset':rows[0]['metadata']['dataset_id']='ds_other'
    if failure=='wrong_catalog_session':rows[0]['metadata']['session_id']='another-session'
    if failure=='preexisting':
        state=load(path);state['preexisting_native_episode_ids']=[raw['episode_id']];atomic(path,state)
    if failure=='ambiguous':rows.append(deepcopy(rows[0]))
    if failure=='changed_manifest':atomic(manifest,{**rows[0]['metadata'],'frames':2})
    if failure=='changed_ledger':(manifest.parent/'frames.jsonl').write_text('{}\n{}\n')
    if failure=='wrong_input_mode':rows[0]['metadata']['input_mode']='manual'
    if failure=='hardware_open':raw['hardware_open']=True
    if failure=='saving':raw['state']='saving'
    if failure=='stop_error':raw['stop_errors']=['unconfirmed']
    if failure=='last_episode_conflict':raw['last_episode']['episode_id']='ep_other'
    before=sha(path)
    with pytest.raises(ValueError):lab_actions.native_record(config,TASK,'finish_recording',{})
    assert sha(path)==before and not (path.parent/f'{TASK}-native-finish.json').exists()
    assert all(call.args[2:] in ((),(None,)) for call in native.call_args_list)


def test_existing_active_finish_ack_is_preserved_when_completed_save_is_rechecked(autosaved):
    config,path,raw,rows,native=autosaved
    finish=path.parent/f'{TASK}-native-finish.json'
    receipt={'native_episode_id':'ep_current','acknowledgement':{'command_queued':'end'}}
    atomic(finish,receipt)
    digest=sha(finish)
    assert lab_actions.native_record(config,TASK,'finish_recording',{})['status']=='already_saved'
    assert sha(finish)==digest and load(finish)==receipt


@pytest.mark.parametrize('conflict',[{'native_episode_id':'ep_foreign'},
    {'native_episode_id':'ep_current','acknowledgement':{'session_id':'foreign-session'}},
    {'native_episode_id':'ep_current','acknowledgement':{'dataset_id':'ds_other'}}])
def test_finish_does_not_replace_a_conflicting_retained_receipt(autosaved,conflict):
    config,path,raw,rows,native=autosaved
    finish=path.parent/f'{TASK}-native-finish.json';atomic(finish,conflict)
    digest=sha(finish)
    with pytest.raises(ValueError,match='retained native Finish'):
        lab_actions.native_record(config,TASK,'finish_recording',{})
    assert sha(finish)==digest


def test_explicit_stop_on_already_saved_episode_remains_a_rejection_with_no_native_write(autosaved):
    config,path,raw,rows,native=autosaved
    with pytest.raises(ValueError,match='not active'):
        lab_actions.native_record(config,TASK,'stop_recording',{'explicit_user_stop':True})
    assert [call.args[1] for call in native.call_args_list]==['/api/status']


def test_active_owned_writer_keeps_original_explicit_native_stop_semantics(autosaved,monkeypatch):
    config,path,raw,rows,native=autosaved
    raw.update(active=True,state='recording',hardware_open=True)
    native=Mock(side_effect=[{'recording':raw},{'state':'stopped'}])
    monkeypatch.setattr('smart_swarm.studio.native_request',native)
    result=lab_actions.native_record(config,TASK,'stop_recording',{'explicit_user_stop':True})
    assert result=={'state':'stopped'}
    assert [call.args[1:] for call in native.call_args_list]==[('/api/status',),('/api/record/stop',{})]
    assert not (path.parent/f'{TASK}-native-finish.json').exists()
