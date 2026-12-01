"""Recognize an exact completed native save without replaying Finish or STOP."""
from pathlib import Path
import re

from .episode import atomic, load
from .lab_pilot_save import started_session


def owned_session(config, task, state, raw):
    dataset=state['studio_dataset_id']
    session=started_session(config,task,dataset)
    if not session or raw.get('dataset_id')!=dataset or raw.get('session_id')!=session:
        raise ValueError('The native writer does not belong to this project attempt dataset and Start session')
    if raw.get('episode_id') in state['preexisting_native_episode_ids']:
        raise ValueError('The native episode predates this attempt')
    return session


def completed_episode(config, state, raw, session):
    from .studio import DATASET_PATTERN, native_request, native_episode_snapshot
    from .so101_modes import episode_mode
    if (raw.get('hardware_open') is not False or raw.get('state') not in ('idle','stopped','ready')
            or raw.get('stop_errors')):
        raise ValueError('Wait for the native writer to finish saving and close its hardware')
    dataset=state['studio_dataset_id']
    episode=raw.get('episode_id') or (raw.get('last_episode') or {}).get('episode_id')
    previous=(raw.get('last_episode') or {}).get('episode_id')
    if (not re.fullmatch(DATASET_PATTERN,dataset) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',episode or '')
            or episode in state['preexisting_native_episode_ids'] or previous not in (None,episode)):
        raise ValueError('The exact completed native episode identity is missing or conflicts')
    records=native_request(config,f'/api/episodes/{dataset}?include_frames=false')
    matches=[row for row in records if row['id']==episode and row['storage']=='episodes'
             and row['metadata'].get('status')=='complete' and row['metadata'].get('dataset_id')==dataset
             and row['metadata'].get('session_id')==session]
    if len(matches)!=1:
        raise ValueError('The exact native completed save is unavailable or ambiguous')
    metadata=matches[0]['metadata']
    if state.get('input_mode') is not None and episode_mode(metadata)!=state['input_mode']:
        raise ValueError('The completed native save differs from the prepared input mode')
    directory=Path(state.get('dataset_path') or config['studio_project']/'data'/dataset)/'episodes'/episode
    identity=native_episode_snapshot(directory/'episode.json',expected_metadata=metadata)
    if state.get('raw_save') and state['raw_save']['recording']!=identity:
        raise ValueError('The already bound native save changed')
    return {'status':'already_saved','dataset_id':dataset,'session_id':session,'episode_id':episode,
            'recording':identity,'native_request_sent':False}


def completed_finish(config, task, state, raw, session):
    acknowledgement=completed_episode(config,state,raw,session)
    path=config['data_root']/'lab'/f'{task}-native-finish.json'
    if path.is_file():
        previous=load(path)
        old=previous.get('acknowledgement') or {}
        if (previous.get('native_episode_id') not in (None,acknowledgement['episode_id'])
                or any(old.get(key,acknowledgement[key])!=acknowledgement[key] for key in ('dataset_id','session_id'))):
            raise ValueError('The retained native Finish receipt belongs to a different recording')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic(path,{'acknowledgement':acknowledgement,'native_episode_id':acknowledgement['episode_id'],
                     'meaning':'Exact native completed save confirmed read-only. No Finish or STOP was sent; admission is unchanged.'})
    return acknowledgement
