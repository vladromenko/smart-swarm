"""Reconcile native pilot saves without assigning event times or scientific success."""
import time
from pathlib import Path
from .episode import atomic, load, sha
from .studio import native_binding, native_request, native_episode_snapshot, require_saved_native_scene, OUTCOMES, ASSISTANCE
from .lab_pilot import pilot_path


def started_session(config, task, dataset):
    """A shared dataset cannot identify which attempt issued the native Start."""
    path = config['data_root']/'lab'/f'{task}-native-start.json'
    if not path.is_file():
        return None
    receipt = load(path)
    acknowledgement = receipt.get('acknowledgement') or {}
    if receipt.get('dataset_id')!=dataset or acknowledgement.get('dataset_id',dataset)!=dataset:
        raise ValueError('Native Start receipt belongs to another pilot dataset')
    session = acknowledgement.get('session_id')
    if not isinstance(session,str) or not session:
        raise ValueError('Native Start receipt has no authoritative session identity')
    return session


def refresh(config, task, *, path=None):
    path = path or pilot_path(config,task)
    state = load(path)
    dataset = state['studio_dataset_id']
    session = started_session(config,task,dataset)
    if session is None:
        return {'status':'pending','reason':'Waiting for the exact native Start session receipt'}
    from .lab_pilot_mode import selection
    from .so101_modes import episode_mode
    from .lab_motor import capture_task
    input_mode = selection(config,task,state)['selected'] if capture_task(task) else None
    records = native_request(config,f'/api/episodes/{dataset}?include_frames=false')
    finish = config['data_root']/'lab'/f'{task}-native-finish.json'
    expected = load(finish).get('native_episode_id') if finish.exists() else state.get('native_episode_id')
    candidates = [row for row in records if row['id'] not in state['preexisting_native_episode_ids']
                  and row['storage']=='episodes' and row['metadata'].get('status')=='complete'
                  and row['metadata'].get('dataset_id')==dataset and row['metadata'].get('session_id')==session
                  and (input_mode is None or episode_mode(row['metadata'])==input_mode)
                  and (expected is None or row['id']==expected)]
    if not candidates:
        return {'status':'pending','reason':'Native writer has no completed save for this attempt'}
    if len(candidates)!=1:
        raise ValueError('Native save is ambiguous. Preserve recordings and reconcile the exact episode')
    row = candidates[0]
    directory = config['studio_project']/'data'/dataset/'episodes'/row['id']
    identity = native_episode_snapshot(directory/'episode.json',expected_metadata=row['metadata'])
    if state.get('raw_save') and state['raw_save']['recording']!=identity:
        raise ValueError('The already bound native pilot save changed')
    state.update(native_episode_id=row['id'],raw_save={'recording':identity,'dataset_id':dataset,'native_session_id':session,
                 'episode_manifest':str(directory/'episode.json'),'saved_event_ns':row['metadata'].get('last_timestamp_ns'),
                 'reconciled_unix_s':time.time()})
    atomic(path,state)
    return {'status':'saved','raw_save':state['raw_save']}


def observe(config, task, arguments):
    from .physical_story_source import story_update
    return story_update(_observe)(config,task,arguments)


def _observe(config, task, arguments):
    path = pilot_path(config,task)
    state = load(path)
    if 'raw_save' not in state:
        raise ValueError('Confirm the completed native save before outcome annotation')
    outcome, assistance = arguments['outcome'],arguments['assistance']
    assistance = {'human_hand_assistance':'manual_scene_assistance','human_relocation':'manual_scene_assistance'}.get(assistance,assistance)
    if outcome not in OUTCOMES or assistance not in ASSISTANCE:
        raise ValueError('Choose an observed placement outcome and assistance or unknown')
    require_saved_native_scene(config,state['studio_dataset_id'],state['native_episode_id'])
    saved = state['raw_save']
    current = native_episode_snapshot(Path(saved['episode_manifest']))
    if current != saved['recording']:
        raise ValueError('The native source changed before the observation was submitted')
    previous = state.get('outcome_observation')
    observation = {'outcome':outcome,'assistance':assistance,'recording':current}
    if previous and any(previous[key]!=value for key,value in observation.items()):
        raise ValueError('An existing outcome cannot be overwritten')
    state.update(status='complete',outcome_observation=previous or {**observation,'annotation_unix_s':time.time()},
                 observed_outcome=outcome)
    atomic(path,state)
    return {'status':'observed','recorded_outcome':state['outcome_observation'],'native_save':saved}


def retain(config, task, arguments):
    path = pilot_path(config,task)
    state = load(path)
    raw = native_request(config,'/api/status')['recording']
    if raw.get('active'):
        raise ValueError('Finish and save the native recording before retaining this interrupted attempt')
    reason = arguments.get('reason','').strip()
    if not reason or len(reason)>300 or state['status']=='complete':
        raise ValueError('An interruption needs an observed reason and an uncompleted attempt')
    refresh(config,task)
    state = load(path)
    state.update(status='incomplete',reason=reason,observed_outcome='unknown')
    atomic(path,state)
    return {'status':'incomplete','reason':reason,'raw_save':state.get('raw_save')}


def review(config, task):
    from pathlib import Path
    from .studio import validate_story_episode
    path = pilot_path(config,task)
    state = load(path)
    if not state.get('raw_save'):
        refresh(config,task)
        state = load(path)
    if not state.get('raw_save'):
        return {'status':'pending','reason':'Waiting for the original native save'}
    try:
        proof = validate_story_episode(config,Path(state['raw_save']['episode_manifest']).parent)
        state['technical_integrity'] = proof
        state['native_export'] = consume_export(config,state)
        observed = state.get('outcome_observation',{})
        label = observed.get('outcome','unknown')
        source = observed.get('assistance','unknown')
        state['scientific_admission'] = ('valid_failed_pilot' if label=='placement_failed' else
            'assisted_pilot' if source=='manual_scene_assistance' else
            'pilot_motor_candidate' if label=='placement_succeeded' and source=='attended_native_motion' else 'unknown_pilot')
        result = {'status':'verified' if state['native_export']['status']=='verified' else 'pending_export',
                  'native_export':state['native_export'],'classification':state['scientific_admission'],'motor_training_eligible':False,
                  'reason':'Component pilot is technical development; study training requires independent groups'}
        result = qualification_admission(config,task,state,result)
    except (ValueError,OSError) as error:
        result = {'status':'retained','reason':str(error),'motor_training_eligible':False}
        state.update(status='rejected',reason='Technical invalidity: '+str(error))
    state['review'] = result
    atomic(path,state)
    return result


def qualification_admission(config, task, state, result):
    opened = config['data_root']/'lab'/f'{task}-native-start.json'
    receipt = load(opened) if opened.is_file() else {}
    qualification = receipt.get('attended_qualification',state.get('attended_qualification'))
    if qualification is not None and qualification.get('current') is not True:
        state['scientific_admission'] = 'pending_attended_qualification'
        return {**result,'classification':state['scientific_admission'],'scientific_eligible':False,
                'attended_qualification':qualification,
                'reason':'Raw native recording retained; scientific qualification was pending at capture. Training is ineligible.'}
    return result


def consume_export(config, state):
    from .research_jobs import admitted
    from .studio import accepted_export
    from .contract import ProtocolError
    from subprocess import SubprocessError
    source = config['studio_project']/'data'/state['studio_dataset_id']
    cache = config['data_root']/'lab/pilot-exports'/state['studio_dataset_id']
    cache.mkdir(parents=True,exist_ok=True)
    try:
        require_saved_native_scene(config,state['studio_dataset_id'],state['native_episode_id'])
        with admitted(config,'smart-swarm-pilot-native-export',archive_only=True) as (_,heartbeat):
            heartbeat()
            export,proof = accepted_export(config,source,cache)
        fields = tuple(state['raw_save']['recording'])
        rows = [{key:row.get(key) for key in fields} for row in proof['episodes']]
        if state['raw_save']['recording'] not in rows:
            raise ValueError('The unchanged native export does not contain this exact saved episode')
        return {'status':'verified','path':str(export),'consumption':proof}
    except (OSError,ValueError,ProtocolError,SubprocessError,RuntimeError) as error:
        return {'status':'pending','reason':str(error),'raw_recording_retained':True}
