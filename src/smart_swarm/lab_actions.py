"""Allowlisted project actions using the existing native and scientific operations."""
import time
from .episode import atomic, load, sha
from .lab_domain import attended_begin, attended_finish, relocation_readiness, session_state
from .physical_story_source import begin, mark, start_relocation, claim_relocation_prompt
from .physical_story_replay import recover_story, predict_selected, terminal_reveal, close_interrupted_story


class StillPending(ValueError):
    """A native operation is still running; reconcile its receipts before retrying."""


def require_study_release(config, task):
    from .lab_cards import all_cards
    card, = [row for row in all_cards(config) if row['story_id'] == task]
    if card.get('plan_version'):
        from .lab_release import verify
        verify(config)


def native_record(config, task, action, args):
    from .studio import native_request
    from .lab_saved_finish import owned_session, completed_finish
    state = session_state(config, task)
    raw = native_request(config, '/api/status')['recording']
    dataset = state['studio_dataset_id']
    if action == 'start_recording':
        return native_start(config,task,dataset,raw,args)
    session = owned_session(config,task,state,raw)
    if action=='finish_recording' and raw.get('active') is False:
        return completed_finish(config,task,state,raw,session)
    if not raw.get('active'):
        raise ValueError('The native writer is not active')
    if action == 'stop_recording':
        if args != {'explicit_user_stop': True}:
            raise ValueError('Explicit native STOP is required')
        return native_request(config, '/api/record/stop', {})
    acknowledgement = native_request(config, '/api/lab/record/finish',
                                     {'dataset_id':dataset,'session_id':session})
    path = config['data_root'] / 'lab' / f'{task}-native-finish.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic(path, {'acknowledgement': acknowledgement, 'native_episode_id': raw.get('episode_id'),
                  'meaning': 'Native save requested. Admission awaits completed writer and source readback.'})
    return acknowledgement


def native_start(config,task,dataset,raw,args):
    from .lab_technical import is_task, start_native
    if is_task(config,task):
        return start_native(config,dataset,raw,args,task)
    from .studio import native_status,native_request
    from .attended_so101 import attended_status
    from .so101_modes import mode
    opened=config['data_root']/'lab'/f'{task}-native-start.json'
    if opened.exists() or raw.get('active') or args.get('explicit_user_start') is not True or set(args)-{'explicit_user_start','input_mode'}:
        raise ValueError('Recording needs an explicit operator start and idle native writer')
    from .lab_motor import capture_task
    if capture_task(task):
        from .lab_pilot_mode import recording_mode
        input_mode=recording_mode(config,task,dataset,args)
    else:
        input_mode=mode(args.get('input_mode','leader'))
    status=native_status(config)
    active_mode=status.get('native_following_readback',{}).get('input_mode','leader')
    if status.get('teleoperation_active') and active_mode!=input_mode:
        raise ValueError('The active native SO101 input mode differs from this recording request')
    qualification=attended_status(config,status,input_mode)
    raw_leader=capture_task(task) and input_mode=='leader'
    if not qualification['current'] and not raw_leader:
        raise ValueError('Complete the current attended SO101 '+input_mode+' and STOP check before recording')
    result=native_request(config,'/api/record/start',{'dataset_id':dataset,'episode_count':1,'auto_advance':False,
                          'input_mode':input_mode,'expected_stop_generation':status['native_stop_generation']})
    opened.parent.mkdir(parents=True,exist_ok=True)
    atomic(opened,{'acknowledgement':result,'dataset_id':dataset,'input_mode':input_mode,
                  'attended_qualification':qualification,'native_stop_generation':status['native_stop_generation']})
    return result


def relocation(config, task):
    from .physical_story_operator import archived_rgb_started
    from .physical_story_source import fleet_manifest
    state = session_state(config, task)
    if 'relocation_prompt_opened' in state:
        return {'prompt_already_granted': True}
    ready = relocation_readiness(state, time.monotonic_ns(), archived_rgb_started(config, state))
    if not ready['ready'] or fleet_manifest(config, state['fleet_capture_id'])['phase'] != 'recording':
        raise StillPending(ready['reason'] or 'Native capture ended')
    saved, granted = claim_relocation_prompt(config, task, state['fleet_capture_id'])
    return {'prompt_granted': granted, 'receipt': str(config['data_root'] / 'physical-stories' / task / 'trial.json')}


def review(config):
    from .physical_story_motor import review_pending_motor
    from .physical_evidence_dataset import publish
    from .physical_motor_dataset import publish as motors
    result = review_pending_motor(config)
    histories, prefixes = publish(config), motors(config)
    record = {'motor_review': result, 'admitted_histories': histories['admitted_histories'],
            'accepted_motor_prefixes': prefixes['prefix_count'], 'exclusions': histories['exclusions'],
            'evidence_manifest': histories['manifest'], 'motor_manifest': prefixes['manifest']}
    atomic(config['data_root'] / 'lab/corpus-progress.json', record)
    return record


def component(config, task, name, args):
    from .lab_pilot import start
    from .lab_pilot_save import observe, review, refresh, retain
    handlers = {'start':lambda:start(config,task,args), 'observe_pilot':lambda:observe(config,task,args),
                'review_pilot':lambda:review(config,task), 'refresh':lambda:refresh(config,task),
                'close_incomplete':lambda:retain(config,task,args)}
    if name not in handlers:
        raise ValueError('Unsupported component pilot action')
    return handlers[name]()


def execute(config, request):
    task, name, args = request['target_id'], request['action'], request['arguments']
    from .lab_technical import is_task, execute as technical
    if is_task(config,task):
        return technical(config,name,args,task)
    if name == 'replace_attempt':
        from .lab_attempts import replace
        return replace(config,task,args)
    from .lab_motor import capture_task, is_task as motor_task, motor_action
    if motor_task(task) and name in ('observe_pilot','review_pilot','review_motor_block'):
        return motor_action(config,task,name,args)
    if capture_task(task) and name not in ('start_recording','finish_recording','stop_recording'):
        return component(config,task,name,args)
    if name == 'start':
        require_study_release(config, task)
        return begin(config, task, staged=True, evaluation_mode=args.get('evaluation_mode', 'blind_offline'))
    if name in ('start_recording', 'finish_recording','stop_recording'):
        return native_record(config, task, name, args)
    if name == 'mark':
        if args.get('phase')!='relocation_closed' and args.get('assistance')=='unknown':
            args = {**args,'assistance':None}
        return mark(config, task, **args)
    if name == 'start_mobile':
        return start_relocation(config, task)
    if name == 'grant_relocation':
        return relocation(config, task)
    if name == 'predict':
        state = session_state(config, task)
        from .physical_story_source import fleet_manifest, FLEET_TERMINAL
        if fleet_manifest(config, state['fleet_capture_id'])['phase'] not in FLEET_TERMINAL:
            raise StillPending('Waiting for native archive finalization')
        return predict_selected(config, task)
    if name == 'reveal':
        return terminal_reveal(config, task, args['outcome'], args['relations_preserved'])
    if name == 'close_incomplete':
        saved_raw(config,task)
        return close_interrupted_story(config, task, args['reason'])
    return auxiliary(config, request)


def auxiliary(config, request):
    action, args = request['action'], request['arguments']
    if action == 'submit_job':
        from .lab_jobs import submit_motor
        return submit_motor(config, args)
    if action == 'freeze_study':
        from .lab_release import freeze
        return freeze(config)
    if action == 'readiness':
        from .lab_readiness import inspect
        return inspect(config)
    if action == 'begin_attended_check':
        return attended_begin(config,args)
    if action == 'confirm_attended_check':
        return attended_finish(config, args)
    if action == 'capture_station':
        from .lab_station import capture
        return capture(config)
    if action == 'confirm_station':
        from .lab_station import confirm
        return confirm(config, args)
    if action == 'review':
        return review(config)
    if action == 'refresh':
        trial = config['data_root'] / 'physical-stories' / request['target_id']
        saved_raw(config,request['target_id'])
        return recover_story(config, trial)
    raise ValueError('Unsupported project action')


def saved_raw(config, task):
    """Bind completed save by native finish identity even when a story marker is absent."""
    from .lab_pilot_save import refresh
    finish = config['data_root']/'lab'/f'{task}-native-finish.json'
    trial = config['data_root']/'physical-stories'/task/'trial.json'
    if finish.exists() and trial.exists():
        return refresh(config,task,path=trial)
