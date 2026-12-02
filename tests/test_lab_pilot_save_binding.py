"""Exact-session native pilot reconciliation with inert files and catalog fixtures."""
import socket
from unittest.mock import Mock

import pytest

from smart_swarm import lab_pilot_save as saving
from smart_swarm.episode import atomic, load, sha
from smart_swarm.lab_pilot import pilot_path


TASK = 'component-pilot-1'
DATASET = 'ds_aaaaaaaaaaaaaaaa'
SESSION = 'session-current-pilot'


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    config = {'data_root':tmp_path/'swarm','studio_project':tmp_path/'native-studio'}
    state = {'task_id':TASK,'task_kind':'component_pilot','status':'placement_recording',
             'studio_dataset_id':DATASET,'preexisting_native_episode_ids':[]}
    path = pilot_path(config,TASK)
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic(path,state)
    atomic(path.parent/f'{TASK}-native-start.json',{'dataset_id':DATASET,
           'acknowledgement':{'dataset_id':DATASET,'session_id':SESSION}})
    def unavailable(*_args, **_kwargs):
        raise AssertionError('These fixtures permit no real network or hardware access')
    monkeypatch.setattr(socket.socket,'connect',unavailable)
    return config,path


def episode(config, identifier, session, *, dataset=DATASET):
    folder = config['studio_project']/'data'/DATASET/'episodes'/identifier
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'frames.jsonl').write_text('{"fixture_only":true}\n')
    metadata = {'status':'complete','dataset_id':dataset,'session_id':session,'frames':1,
                'frames_sha256':sha(folder/'frames.jsonl')}
    atomic(folder/'episode.json',metadata)
    return {'id':identifier,'storage':'episodes','metadata':metadata}


def finish(config, identifier):
    atomic(config['data_root']/'lab'/f'{TASK}-native-finish.json',{'native_episode_id':identifier})


@pytest.mark.parametrize('session',['older-same-dataset-session','foreign-session'])
def test_same_dataset_foreign_session_never_attaches_even_when_finish_names_episode(pilot, monkeypatch, session):
    config,path = pilot
    row = episode(config,'ep_foreign',session)
    finish(config,row['id'])
    native = Mock(return_value=[row])
    monkeypatch.setattr(saving,'native_request',native)
    before = sha(path)
    result = saving.refresh(config,TASK)
    assert result['status']=='pending' and 'raw_save' not in load(path)
    assert sha(path)==before
    native.assert_called_once_with(config,f'/api/episodes/{DATASET}?include_frames=false')


@pytest.mark.parametrize('status',['placement_recording','incomplete'])
def test_matching_start_session_saves_amid_older_dataset_episodes_and_preserves_state(pilot, monkeypatch, status):
    config,path = pilot
    state = load(path)
    state.update(status=status,reason='Retain the interruption' if status=='incomplete' else None)
    atomic(path,state)
    foreign = episode(config,'ep_old','older-native-session')
    current = episode(config,'ep_current',SESSION)
    monkeypatch.setattr(saving,'native_request',Mock(return_value=[foreign,current]))
    originals = {p:sha(p) for p in (config['studio_project']/'data'/DATASET/'episodes').glob('*/*')}
    result = saving.refresh(config,TASK)
    saved = load(path)
    assert result['status']=='saved' and saved['native_episode_id']=='ep_current'
    assert saved['raw_save']['native_session_id']==SESSION and saved['status']==status
    assert saved['reason']==state['reason'] and 'outcome_observation' not in saved
    assert {p:sha(p) for p in originals}==originals
    finish(config,'ep_current')
    assert saving.refresh(config,TASK)['raw_save']['recording']==saved['raw_save']['recording']


def test_same_session_wrong_dataset_is_not_a_candidate(pilot, monkeypatch):
    config,path = pilot
    row = episode(config,'ep_foreign_dataset',SESSION,dataset='ds_bbbbbbbbbbbbbbbb')
    finish(config,row['id'])
    monkeypatch.setattr(saving,'native_request',Mock(return_value=[row]))
    before = sha(path)
    assert saving.refresh(config,TASK)['status']=='pending'
    assert sha(path)==before


def test_finish_cannot_select_older_session_instead_of_the_current_session(pilot, monkeypatch):
    config,path = pilot
    old = episode(config,'ep_old','older-native-session')
    current = episode(config,'ep_current',SESSION)
    finish(config,'ep_old')
    monkeypatch.setattr(saving,'native_request',Mock(return_value=[old,current]))
    assert saving.refresh(config,TASK)['status']=='pending'
    assert 'raw_save' not in load(path)


@pytest.mark.parametrize('receipt',[None,{'dataset_id':'ds_other','acknowledgement':{'session_id':SESSION}},
                                  {'dataset_id':DATASET,'acknowledgement':{}},
                                  {'dataset_id':DATASET,'acknowledgement':{'dataset_id':'ds_other','session_id':SESSION}}])
def test_missing_or_conflicting_start_proof_cannot_attach_unrelated_saves(pilot, monkeypatch, receipt):
    config,path = pilot
    opened = path.parent/f'{TASK}-native-start.json'
    if receipt is None:
        opened.unlink()
    else:
        atomic(opened,receipt)
    native = Mock(side_effect=AssertionError('No catalog call before a valid Start session proof'))
    monkeypatch.setattr(saving,'native_request',native)
    before = sha(path)
    if receipt is None:
        assert saving.refresh(config,TASK)['status']=='pending'
    else:
        with pytest.raises(ValueError,match='Native Start receipt'):
            saving.refresh(config,TASK)
    assert sha(path)==before and 'raw_save' not in load(path)
    native.assert_not_called()


@pytest.mark.parametrize('status',['placement_recording','incomplete'])
def test_manual_prepared_mode_is_retained_through_exact_session_save_recovery(pilot, monkeypatch, status):
    from smart_swarm.lab_pilot_mode import selection
    config,path = pilot
    state = load(path);state.update(input_mode='manual',status=status,reason='Retained fixture interruption')
    atomic(path,state)
    opened = path.parent/f'{TASK}-native-start.json'
    receipt = load(opened);receipt['input_mode']='manual';atomic(opened,receipt)
    current = episode(config,'ep_manual_current',SESSION)
    current['metadata']['input_mode']='manual'
    manifest = config['studio_project']/'data'/DATASET/'episodes'/current['id']/'episode.json'
    atomic(manifest,current['metadata'])
    atomic(path.parent/'attended-window.json',{'input_mode':'leader'})
    monkeypatch.setattr(saving,'native_request',Mock(return_value=[current]))
    assert saving.refresh(config,TASK)['status']=='saved'
    saved = load(path)
    assert saved['input_mode']=='manual' and saved['status']==status and saved['reason']==state['reason']
    assert selection(config,TASK)['selected']=='manual' and selection(config,TASK)['bound']
    assert saving.refresh(config,TASK)['raw_save']['recording']==saved['raw_save']['recording']


def test_even_exact_session_cannot_save_a_different_mode_than_prepared(pilot, monkeypatch):
    config,path = pilot
    state = load(path);state['input_mode']='manual';atomic(path,state)
    opened = path.parent/f'{TASK}-native-start.json'
    receipt = load(opened);receipt['input_mode']='manual';atomic(opened,receipt)
    row = episode(config,'ep_wrong_mode',SESSION)
    row['metadata']['input_mode']='leader'
    monkeypatch.setattr(saving,'native_request',Mock(return_value=[row]))
    original = sha(path)
    assert saving.refresh(config,TASK)['status']=='pending'
    assert sha(path)==original and 'raw_save' not in load(path)
