"""An isolated agent-operated native recording check, excluded from research plans."""
import math
from pathlib import Path
import re
import time

from .episode import atomic, load

TASK = 'so101-technical-hardware-check'
PURPOSE = 'technical_hardware_check'
SETTINGS = {'recording_protocol':PURPOSE,'recording_actor':'codex_agent',
            'user_attended_authorization':True,'training_demonstration':False,
            'recording_outcome':'unknown','assisted':True,
            'auto_advance':False,'keep_open':False,'auto_annotate':False,'sam_live_preview':False}


def cards(config):
    from .lab_attempts import registry, replacement_card
    original = card()
    return [original]+[replacement_card(original,item) for item in registry(config)['attempts']
                       if item['kind']==PURPOSE and item['allocation_id']==TASK]


def is_task(config, task):
    return task==TASK or (re.fullmatch(re.escape(TASK)+r'-attempt-[0-9]+',task) is not None
                          and any(row['task_id']==task for row in cards(config)[1:]))


def state_path(config, task=TASK):
    if not is_task(config,task):
        raise ValueError('Unknown registered technical attempt')
    return config['data_root']/'lab'/f'{task}.json'


def state(config, task=TASK):
    path = state_path(config,task)
    return load(path) if path.is_file() else None


def card():
    return {'api_version':'homebrain.lab.v1','project_id':'smart-swarm','task_id':TASK,
            'title':'SO101 technical hardware check','dataset_intent':PURPOSE,
            'plan_revision':'incident-technical-check-v1','protocol_revision':'technical-hardware-check-v1',
            'source_group_id':TASK,'split':'excluded','required_robots':['SO101'],
            'ordered_cameras':['so101-1/wrist','so101-1/top'],'setup_media':[],
            'setup':['Codex agent operates only the explicitly user-authorized, user-attended bounded point check.',
                     'Keep the workspace clear and STOP reachable. Select manual input; no placement is requested.',
                     'Retain original state, transmitted actions, input provenance, both cameras and timestamps. Outcome stays unknown.'],
            'native_control_profile':'existing Studio manual input and STOP','outcomes':[],
            'eligibility':'never_training_demonstration','native':dict(SETTINGS),
            'validation':'Exact native raw save only; no placement observation, export, scientific admission or training.'}


def present(config, task=TASK):
    saved = state(config,task)
    step, actions = 'prepare',['start']
    instruction = 'Prepare this separate technical hardware check. Preparation never enables motors or recording.'
    if saved:
        step, actions = 'prepared',['start_recording']
        instruction = 'Select manual input and explicitly Start control. Start recording only the authorized technical point check.'
    if (config['data_root']/'lab'/f'{task}-native-start.json').is_file():
        step, actions = 'record',['finish_recording']
        instruction = 'Only the authorized bounded point inputs are permitted. Finish and save the technical raw recording.'
    if (config['data_root']/'lab'/f'{task}-native-finish.json').is_file():
        step, actions = 'save',['refresh']
        instruction = 'Wait for native finalization, then check the exact saved technical recording. No outcome confirmation is requested.'
    if saved and saved.get('raw_save'):
        step, actions = 'review',['refresh']
        instruction = 'Technical raw recording retained. Placement qualification remains separate and unchanged. No task outcome is asserted.'
    if saved and saved['status']=='incomplete':
        step, actions = 'incomplete',['replace_attempt']
        instruction = 'Interrupted technical attempt retained. Prepare an explicit replacement; no controls or recording restart automatically.'
    current, = [row for row in cards(config) if row['task_id']==task]
    return {**current,'step':step,'allowed_actions':actions,'instruction':instruction}


def require_metadata(metadata):
    settings = metadata.get('settings',metadata)
    fields = SETTINGS if 'settings' in metadata else ('recording_protocol','recording_actor','user_attended_authorization','training_demonstration')
    if any(settings.get(key)!=SETTINGS[key] for key in fields):
        raise ValueError('The native binding lacks the exact authorized technical recording classification')
    if metadata.get('source')!='hardware' or PURPOSE not in metadata.get('task',''):
        raise ValueError('Expected a separately named native hardware technical check')


def binding(config, task=TASK):
    from .studio import native_request
    state_path(config,task)
    path = config['data_root']/'lab'/f'{task}-binding.json'
    previous = load(path) if path.exists() else None
    catalog = native_request(config,'/api/status')['datasets']
    metadata = next((row for row in catalog if previous and row['dataset_id']==previous['dataset_id']),None)
    if previous and metadata is None:
        raise ValueError('The retained technical dataset is unavailable; do not replace its binding')
    if metadata is None:
        metadata = native_request(config,'/api/datasets',{'name':'Smart Swarm / SO101 technical hardware check',
            'task':'technical_hardware_check: Codex agent bounded point check; no placement or training demonstration',
            'source':'hardware','camera_mode':'two_camera','target_episodes':1,**SETTINGS})
    require_metadata(metadata)
    if not re.fullmatch(r'ds_[a-f0-9]{16}',metadata['dataset_id']) or metadata.get('camera_mode')!='two_camera':
        raise ValueError('Unexpected technical dataset identity or camera mode')
    folder = Path(metadata['path'])
    if not folder.is_absolute():
        raise ValueError('Native Studio must report the actual absolute dataset path')
    record = {'dataset_id':metadata['dataset_id'],'dataset_path':str(folder),'purpose':PURPOSE,**SETTINGS}
    if previous and record!=previous:
        raise ValueError('The retained technical dataset binding changed')
    if previous is None:
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic(path,record)
    return record


def preflight(config, *, active=False):
    from .studio import native_status, require_recording_lease
    from .attended_so101 import idle_hardware_snapshot
    from .so101_modes import devices
    status = native_status(config)
    if not active:
        idle_hardware_snapshot(status,'manual')
    else:
        require_manual_control(config,status)
    required = devices('manual')
    identities = status['native_device_identities']
    if not all(status['inventory_present'][key] and identities[key] for key in required) or len({identities[key] for key in required})!=len(required):
        raise ValueError('The native follower and both distinct cameras must be connected')
    if not all(status['native_camera_preview'][role]['fresh'] for role in ('wrist','top')):
        raise ValueError('Both native camera previews must be fresh')
    if status['policy_active'] or status.get('learning_job_active') or status['native_stop_check_required']:
        raise ValueError('Resolve the native policy, learning or STOP conflict first')
    require_recording_lease(config)
    return status


def require_manual_control(config, status):
    from .studio import native_request
    report = status['native_following_readback']
    if (status['recording_active'] or not status['teleoperation_active'] or not status['native_arm_hardware_open']
            or report.get('input_mode')!='manual' or report.get('phase')!='manual'
            or report.get('state')!='teleoperating' or report.get('source')!='hardware'
            or report.get('error') is not None or bool(report.get('stop_errors'))):
        raise ValueError('Explicitly Start the native manual controller for this technical check first')
    lease = native_request(config,'/api/lab/lease')
    stamp = report.get('last_sample_ns')
    age = (time.monotonic_ns()-stamp)/1e9 if type(stamp) is int else -1
    if not (lease.get('active') or {}).get('operation_id') or not 0<=age<=lease.get('lease_seconds',0):
        raise ValueError('Fresh native samples and the existing active native browser lease are required')
    calibration = status['native_calibration_readback_monotonic_ns'].get('follower')
    digest = report.get('calibration_sha256',{}).get('follower')
    if (status['native_calibration_readback'].get('follower') is not True or type(calibration) is not int
            or not 0<calibration<=stamp or not re.fullmatch(r'[a-f0-9]{64}',digest or '')):
        raise ValueError('The active native follower calibration must be verified from live readback')
    capabilities = native_request(config,'/api/lab/manual/capabilities')
    joints = capabilities.get('joints',[])
    if capabilities.get('input_mode')!='manual' or len(joints)!=6 or any(
            not all(isinstance(joint.get(key),(int,float)) and math.isfinite(joint[key]) for key in ('min','max'))
            or joint['min']>=joint['max'] for joint in joints):
        raise ValueError('The existing native six-joint calibrated bounds are unavailable')


def prepare(config, arguments, task=TASK):
    from .studio import native_request
    if arguments:
        raise ValueError('Technical preparation takes no outcome or qualification assertions')
    existing = state(config,task)
    if existing:
        return existing
    preflight(config)
    bound = binding(config,task)
    rows = native_request(config,f"/api/episodes/{bound['dataset_id']}?include_frames=false")
    record = {'task_id':task,'task_kind':PURPOSE,'status':'prepared','studio_dataset_id':bound['dataset_id'],
              'dataset_path':bound['dataset_path'],'preexisting_native_episode_ids':[row['id'] for row in rows],
              'technical_check':dict(SETTINGS),'scientific_admission':'excluded','training_demonstration':False}
    atomic(state_path(config,task),record)
    return record


def start_native(config, dataset, raw, arguments, task=TASK):
    from .studio import native_request
    path = config['data_root']/'lab'/f'{task}-native-start.json'
    if path.exists() or raw.get('active') or arguments!={'explicit_user_start':True,'input_mode':'manual'}:
        raise ValueError('Technical recording requires one explicit manual Start and an idle native writer')
    saved = state(config,task)
    bound = binding(config,task)
    if not saved or saved['studio_dataset_id']!=dataset or bound['dataset_id']!=dataset:
        raise ValueError('Prepare and retain the exact technical dataset before recording')
    status = preflight(config,active=True)
    result = native_request(config,'/api/record/start',{'dataset_id':dataset,'episode_count':1,
        'auto_advance':False,'keep_open':False,'input_mode':'manual',
        'expected_stop_generation':status['native_stop_generation']})
    atomic(path,{'acknowledgement':result,'dataset_id':dataset,'input_mode':'manual','technical_check':dict(SETTINGS)})
    return result


def refresh(config, task=TASK):
    from .studio import native_request, native_episode_snapshot
    saved = state(config,task)
    finish = config['data_root']/'lab'/f'{task}-native-finish.json'
    opened = config['data_root']/'lab'/f'{task}-native-start.json'
    if not saved or not finish.is_file() or not opened.is_file():
        return {'status':'pending','reason':'Waiting for the explicit native Start and Finish receipts'}
    session = load(opened)['acknowledgement'].get('session_id')
    receipt = load(finish)
    if receipt.get('interrupted_before_finish'):
        from .lab_technical_recovery import restore_retention
        saved = restore_retention(config,task,saved,receipt,session)
        if saved['retained_native']['storage']=='quarantine':
            return {'status':'incomplete','retained_native':saved['retained_native'],'interrupted_before_finish':True}
    episode = receipt.get('native_episode_id')
    rows = native_request(config,f"/api/episodes/{saved['studio_dataset_id']}?include_frames=false")
    matches = [row for row in rows if session and episode and row['id']==episode
               and row['id'] not in saved['preexisting_native_episode_ids'] and row['storage']=='episodes'
               and row['metadata'].get('session_id')==session and row['metadata'].get('dataset_id')==saved['studio_dataset_id']
               and row['metadata'].get('status')=='complete']
    if not matches:
        return {'status':'pending','reason':'The exact native technical episode has not finalized'}
    if len(matches)!=1:
        raise ValueError('The native technical save is ambiguous')
    row = matches[0]
    require_metadata(row['metadata'])
    if row['metadata'].get('data_kind')!=PURPOSE or row['metadata'].get('input_mode')!='manual':
        raise ValueError('The completed native episode lost its technical/manual classification')
    manifest = Path(saved['dataset_path'])/'episodes'/episode/'episode.json'
    identity = native_episode_snapshot(manifest,expected_metadata=row['metadata'])
    if saved.get('raw_save') and saved['raw_save']['recording']!=identity:
        raise ValueError('The already retained native technical save changed')
    saved.update(status='incomplete' if saved.get('interrupted_before_finish') else 'saved',native_episode_id=episode,raw_save={'recording':identity,
        'dataset_id':saved['studio_dataset_id'],'native_session_id':session,'episode_manifest':str(manifest),
        'recording_actor':'codex_agent','outcome':'unknown','training_demonstration':False,'scientific_admission':'excluded'})
    atomic(state_path(config,task),saved)
    return {'status':saved['status'],'raw_save':saved['raw_save'],'training_demonstration':False,'scientific_admission':'excluded'}


def execute(config, action, arguments, task=TASK):
    if not is_task(config,task):
        raise ValueError('Unknown registered technical attempt')
    if action=='start':
        return prepare(config,arguments,task)
    if action=='refresh' and not arguments:
        return refresh(config,task)
    if action=='replace_attempt':
        from .lab_attempts import replace
        preflight(config)
        return replace(config,task,arguments)
    if action=='finish_recording' and not arguments:
        from .lab_technical_recovery import finish
        return finish(config,task)
    if action=='start_recording':
        from .lab_actions import native_record
        return native_record(config,task,action,arguments)
    raise ValueError('Only explicit technical preparation, native recording/Finish and raw readback are permitted')
