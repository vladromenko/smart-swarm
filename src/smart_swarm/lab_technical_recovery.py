"""Retain an interrupted technical native attempt without replaying its effects."""
from pathlib import Path

from .episode import atomic, load, sha
from . import lab_technical as technical


def owned_recording(config, task):
    from .studio import native_request
    saved = technical.state(config,task)
    opened = config['data_root']/'lab'/f'{task}-native-start.json'
    if not saved or not opened.is_file():
        raise ValueError('An exact retained technical Start receipt is required')
    session = load(opened)['acknowledgement'].get('session_id')
    raw = native_request(config,'/api/status')['recording']
    if not session or raw.get('dataset_id')!=saved['studio_dataset_id'] or raw.get('session_id')!=session:
        raise ValueError('The native writer does not match this technical dataset and session')
    if not raw.get('episode_id') or raw['episode_id'] in saved['preexisting_native_episode_ids']:
        raise ValueError('The native episode is missing or predates this technical attempt')
    return saved,session,raw


def retained_episode(config, saved, session, raw):
    from .studio import native_request
    rows = native_request(config,f"/api/episodes/{saved['studio_dataset_id']}?include_frames=false")
    matches = [row for row in rows if row['id']==raw['episode_id']]
    if len(matches)!=1:
        raise ValueError('The exact stopped native episode is unavailable or ambiguous')
    row, = matches
    metadata = row['metadata']
    if (metadata.get('dataset_id')!=saved['studio_dataset_id'] or metadata.get('session_id')!=session
            or metadata.get('input_mode')!='manual' or metadata.get('data_kind')!=technical.PURPOSE
            or row['storage'] not in ('episodes','quarantine')):
        raise ValueError('The retained episode has a foreign identity, storage or input mode')
    technical.require_metadata(metadata)
    path = Path(saved['dataset_path'])/row['storage']/row['id']/'episode.json'
    actual = load(path)
    if actual!=metadata:
        raise ValueError('The retained native metadata differs from its catalog readback')
    return {'episode_id':row['id'],'dataset_id':saved['studio_dataset_id'],
            'native_session_id':session,'storage':row['storage'],
            'status':metadata.get('status'),'episode_manifest':str(path),'metadata_sha256':sha(path),
            'recording_actor':'codex_agent','outcome':'unknown','training_demonstration':False,
            'scientific_admission':'excluded','native_request_sent':False}


def require_stopped(config, raw):
    from .studio import native_status
    native = native_status(config)
    flags = ('recording_active','teleoperation_active','policy_active',
             'native_arm_hardware_open','native_stop_check_required')
    if (any(native.get(key) is not False for key in flags) or raw.get('hardware_open') is not False
            or raw.get('state') not in ('idle','stopped','failed','error','ready') or raw.get('stop_errors')):
        raise ValueError('Wait for confirmed native idle/STOP before retaining an interrupted technical attempt')


def restore_retention(config, task, saved, receipt, session):
    retained = receipt['acknowledgement']
    expected = Path(saved['dataset_path'])/retained['storage']/retained['episode_id']/'episode.json'
    if (retained.get('dataset_id')!=saved['studio_dataset_id'] or retained.get('native_session_id')!=session
            or retained.get('storage') not in ('episodes','quarantine') or retained['episode_id'] in saved['preexisting_native_episode_ids']
            or retained.get('recording_actor')!='codex_agent' or retained.get('training_demonstration') is not False
            or retained.get('outcome')!='unknown' or retained.get('scientific_admission')!='excluded'
            or retained.get('episode_manifest')!=str(expected) or retained.get('metadata_sha256')!=sha(expected)):
        raise ValueError('Interrupted technical retention receipt does not match its preserved native source')
    if not saved.get('interrupted_before_finish'):
        saved.update(status='incomplete',native_episode_id=retained['episode_id'],interrupted_before_finish=True,
                     reason='Native writer stopped before explicit Finish. Original evidence is retained; no successful check is asserted.',
                     retained_native=retained)
        atomic(technical.state_path(config,task),saved)
    return saved


def retain(config, task, saved, session, raw):
    require_stopped(config,raw)
    retained = retained_episode(config,saved,session,raw)
    receipt = {'native_episode_id':retained['episode_id'],'interrupted_before_finish':True,
               'acknowledgement':retained,'meaning':'Explicit retention after native stop, not a repeated native Finish or successful check.'}
    path = config['data_root']/'lab'/f'{task}-native-finish.json'
    atomic(path,receipt)
    saved = restore_retention(config,task,saved,receipt,session)
    if retained['storage']=='episodes' and retained['status']=='complete':
        try:
            technical.refresh(config,task)
        except ValueError as error:
            saved['retained_native']['raw_validation_error'] = str(error)
            atomic(technical.state_path(config,task),saved)
    return {'status':'incomplete','interrupted_before_finish':True,'retained_attempt':task,
            'retained_native':technical.state(config,task)['retained_native']}


def finish(config, task=technical.TASK):
    from .lab_actions import native_record
    saved,session,raw = owned_recording(config,task)
    existing = config['data_root']/'lab'/f'{task}-native-finish.json'
    if existing.is_file():
        return technical.refresh(config,task)
    if raw.get('active'):
        return native_record(config,task,'finish_recording',{})
    return retain(config,task,saved,session,raw)
