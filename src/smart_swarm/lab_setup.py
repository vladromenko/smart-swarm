"""Guide the attended SO101 check without asserting unobserved physical readiness."""
from .episode import load,sha
from .physical_story_source import homebrain_boot


def completed(config):
    views = config['data_root']/'lab/station-views.json'
    receipt = config['data_root']/'so101-pilot/attended-preflight.json'
    window = config['data_root']/'lab/attended-window.json'
    if not all(path.is_file() for path in (views,receipt,window)):
        return False
    record,started = load(receipt),load(window)
    return bool(record.get('homebrain_boot_id')==homebrain_boot() and
                record.get('started_monotonic_ns')==started.get('started_monotonic_ns') and
                record.get('station_views_sha256')==sha(views) and
                record.get('operator_confirmed_framing_tracking_and_stop') is True)


def present(config, card):
    root = config['data_root']/'lab'
    views,window = root/'station-views.json',root/'attended-window.json'
    actions = ['capture_station','readiness']
    instruction = 'Check both live SO101 views. Capture the current station framing before the attended check.'
    if views.exists():
        actions = ['begin_attended_check','capture_station','readiness']
        instruction = 'Begin the attended check. This opens a verification window without enabling motion or recording.'
    current_window = bool(views.exists() and window.exists() and load(window).get('station_views_sha256')==sha(views)
                          and load(window).get('homebrain_boot_id')==homebrain_boot())
    if current_window:
        actions = ['confirm_attended_check','begin_attended_check','capture_station','readiness']
        instruction = 'Enable native control explicitly. Check leader following and release visibility, then use STOP SO101. Confirm only after controls close.'
    ready = completed(config)
    if ready:
        actions = ['readiness','begin_attended_check','capture_station','confirm_station','freeze_study','submit_job']
        instruction = 'The attended check is recorded. Open the recommended SO101 pilot. Preparation rechecks native devices and calibration.'
    return {**card,'allowed_actions':actions,'instruction':instruction,'component_ready_to_prepare':ready,
            'control_preparation_allowed':bool(not ready and current_window),
            'recommended_action':actions[0]}
