"""Presentation-free Smart Swarm phases for Homebrain Lab and the terminal client."""
import time
from .episode import atomic, load, sha
from .physical_story_source import STATIONARY_LEAD_IN_S, SETTLED_TANK_S, FLEET_WINDOW_S

MIN_RELOCATION_S = 15


def relocation_readiness(state, now_ns, rgb_started):
    acknowledgement = state.get('fleet_acknowledgement')
    if acknowledgement is None:
        return {'ready': False, 'reason': 'Waiting for native recording acknowledgement', 'seconds_remaining': None}
    age = (now_ns - acknowledgement['monotonic_ns']) / 1e9
    remaining = state['fleet_window_s'] - age
    ready = age >= STATIONARY_LEAD_IN_S and rgb_started and remaining >= MIN_RELOCATION_S
    return {'ready': ready, 'seconds_remaining': max(0, round(remaining, 1)),
            'hold_seconds': max(0, round(STATIONARY_LEAD_IN_S - age, 1)),
            'reason': None if ready else 'Waiting for stationary lead-in and archived RGB with time for relocation',
            'settled_hold_seconds': SETTLED_TANK_S}


def session_state(config, task):
    from .lab_technical import is_task, state
    if is_task(config,task):
        return state(config,task)
    from .lab_motor import capture_task, is_task as motor_task, imported_state
    if motor_task(task) and imported_state(config,task) is not None:
        return imported_state(config,task)
    if capture_task(task):
        from .lab_pilot import pilot_path
        path = pilot_path(config, task)
        if not path.exists():
            return None
        state = {**load(path),'task_kind':'motor_demonstration' if motor_task(task) else 'component_pilot'}
        state.pop('markers',None)
        return state
    path = config['data_root'] / 'physical-stories' / task / 'trial.json'
    return load(path) if path.exists() else None


def phase(config, task):
    state = session_state(config, task)
    if state is None:
        return 'setup', ['start'], 'Prepare the scene and confirm readiness before recording.'
    status, markers = state['status'], state['markers']
    if status in ('complete', 'incomplete', 'rejected'):
        consumed = state.get('card',{}).get('split')=='test' and state.get('decision')
        actions = ['review'] if status=='complete' or consumed else ['review','replace_attempt']
        return status, actions, 'Evidence is retained. Review the observed result before resetting or replacing technical failure.'
    if status == 'pending_reveal':
        return status, ['reveal', 'close_incomplete'], 'Keep the relation fixed. Reveal the outcome only in the evaluator view.'
    if status == 'placement_recording':
        if 'placement_closed' in markers:
            return 'save_placement', ['finish_recording', 'start_mobile', 'close_incomplete'], 'Save the native episode and stop controls. Keep the carrier fixed.'
        return status, ['start_recording', 'mark', 'finish_recording', 'close_incomplete'], 'Use the selected native SO101 input mode. Confirm the observed placement after withdrawal.'
    if status == 'preparing':
        return status, ['refresh'], 'Waiting for the native Explorer acknowledgement.'
    if 'relocation_closed' in markers:
        return 'settled_capture', ['predict', 'close_incomplete'], 'Keep the carrier still for Tank and then ROSMASTER until native readback ends.'
    if 'relocation_prompt_opened' in state:
        return 'relocation', ['mark', 'close_incomplete'], 'Move the carrier once. Confirm immediately when it settles, then keep it still.'
    return 'mobile_lead_in', ['grant_relocation', 'close_incomplete'], 'Keep the scene still while recorded RGB and stationary lead-in are checked.'


def attended_begin(config,arguments=None):
    from .attended_so101 import idle_hardware_snapshot
    from .so101_modes import mode
    from .physical_story_source import homebrain_boot
    from .studio import native_status
    root = config['data_root'] / 'lab'
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'attended-window.json'
    views = root/'station-views.json'
    if not views.exists():
        raise ValueError('Capture current station views before opening the attended check')
    arguments=arguments or {}
    if set(arguments)-{'input_mode'}:raise ValueError('Unsupported attended-check arguments')
    input_mode=mode(arguments.get('input_mode','leader'))
    value = {'station_views_sha256':sha(views),'before': idle_hardware_snapshot(native_status(config),input_mode), 'started_monotonic_ns': time.monotonic_ns(),
             'input_mode':input_mode,
             'homebrain_boot_id': homebrain_boot()}
    atomic(path, value)
    return {'receipt': str(path), 'sha256': sha(path),'input_mode':input_mode}


def attended_finish(config, observations):
    from .attended_so101 import idle_hardware_snapshot, verify_window, receipt_path, SCHEMA
    from .physical_story_source import homebrain_boot
    from .studio import native_status
    from .so101_modes import mode
    if observations.get('framing_tracking_stop_confirmed') is not True or set(observations)-{'framing_tracking_stop_confirmed','input_mode'}:
        raise ValueError('Explicit attended framing, tracking and STOP observations are required')
    before = load(config['data_root'] / 'lab/attended-window.json')
    input_mode=mode(observations.get('input_mode','leader'))
    if before.get('input_mode','leader')!=input_mode:raise ValueError('The attended check input mode changed; begin a new check')
    if before['homebrain_boot_id'] != homebrain_boot():
        raise ValueError('The attended check crossed a Homebrain reboot')
    views = config['data_root']/'lab/station-views.json'
    if not views.exists() or before.get('station_views_sha256')!=sha(views):
        raise ValueError('Station framing changed during the attended check. Capture and begin a new check')
    after, finished = idle_hardware_snapshot(native_status(config),input_mode), time.monotonic_ns()
    verify_window(before['before'], after, before['started_monotonic_ns'], finished,input_mode)
    path = receipt_path(config,input_mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**before, 'schema': SCHEMA, 'after': after, 'finished_monotonic_ns': finished,
              'operator_confirmed_framing_tracking_and_stop': True, 'recorded_unix_s': time.time(),
              'motion_requested_by_smart_swarm': False}
    atomic(path, record)
    return {'receipt': str(path), 'sha256': sha(path),'input_mode':input_mode}
