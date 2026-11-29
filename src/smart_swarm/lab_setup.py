"""Guide the attended SO101 check without asserting unobserved physical readiness."""
from .episode import load,sha
from .physical_story_source import homebrain_boot
from .so101_modes import selected
from .attended_so101 import receipt_path


def completed(config):
    from .attended_so101 import attended_status
    from .studio import native_status
    views = config['data_root']/'lab/station-views.json'
    input_mode=selected(config)
    receipt = receipt_path(config,input_mode)
    window = config['data_root']/'lab/attended-window.json'
    if not all(path.is_file() for path in (views,receipt,window)):
        return False
    record,started = load(receipt),load(window)
    bound=bool(record.get('homebrain_boot_id')==homebrain_boot() and record.get('input_mode','leader')==input_mode and
                record.get('started_monotonic_ns')==started.get('started_monotonic_ns') and
                record.get('station_views_sha256')==sha(views) and
                record.get('operator_confirmed_framing_tracking_and_stop') is True)
    if not bound:return False
    try:return attended_status(config,native_status(config),input_mode).get('current') is True
    except (OSError,ValueError,KeyError,TypeError):return False


def recorded_window(config,input_mode):
    receipt=receipt_path(config,input_mode)
    window=config['data_root']/'lab/attended-window.json'
    return bool(receipt.is_file() and window.is_file()
                and load(receipt).get('started_monotonic_ns')==load(window).get('started_monotonic_ns'))


def present(config, card):
    root = config['data_root']/'lab'
    views,window = root/'station-views.json',root/'attended-window.json'
    input_mode=selected(config)
    ready=completed(config)
    actions = ['capture_station','readiness']
    instruction = 'Check both live SO101 views. Capture the current station framing before the attended check.'
    if views.exists():
        actions = ['begin_attended_check','capture_station','readiness']
        instruction = 'Begin the attended check. This opens a verification window without enabling motion or recording.'
    current_window = bool(views.exists() and window.exists() and load(window).get('station_views_sha256')==sha(views)
                          and load(window).get('homebrain_boot_id')==homebrain_boot()
                          and (ready or not recorded_window(config,input_mode)))
    if current_window:
        actions = ['confirm_attended_check','begin_attended_check','capture_station','readiness']
        motion='manual arm joint jog, gripper movement' if input_mode=='manual' else 'leader following'
        instruction = 'Enable native '+input_mode+' control explicitly. Check '+motion+' and release visibility, then use STOP SO101. Confirm only after controls close.'
    if ready:
        actions = ['readiness','begin_attended_check','capture_station','confirm_station','freeze_study','submit_job']
        instruction = 'The attended check is recorded. Open the recommended SO101 pilot. Preparation rechecks native devices and calibration.'
    return {**card,'allowed_actions':actions,'instruction':instruction,'input_mode':input_mode,'component_ready_to_prepare':ready,
            'control_preparation_allowed':bool(not ready and current_window),
            'recommended_action':actions[0]}
