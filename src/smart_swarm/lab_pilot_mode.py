"""Attempt-owned pilot input mode; a station window cannot switch a prepared attempt."""
from pathlib import Path

from .episode import load
from .so101_modes import episode_mode, mode


def qualifications(config):
    """One passive current read for both modes; cached readiness is not qualification."""
    from .attended_so101 import attended_status
    from .contract import ProtocolError
    from .studio import native_status
    try:
        native = native_status(config)
        return {value:qualification_result(attended_status(config,native,value)) for value in ('leader','manual')}
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ProtocolError) as error:
        return {value:{'current':False,'input_mode':value,
                'reason_code':'ATTENDED_QUALIFICATION_REQUIRED',
                'reason':'Current Studio qualification is unavailable: '+str(error)} for value in ('leader','manual')}


def qualification_result(result):
    if result['current']:
        return result
    missing = 'Studio calibration live readback is unavailable for this attended check'
    return {**result,'reason_code':'CURRENT_NATIVE_READBACK_REQUIRED' if result.get('reason')==missing
            else 'ATTENDED_QUALIFICATION_REQUIRED'}


def saved_state(config, task):
    from .lab_motor import is_task, imported_state
    if is_task(task):
        retained = imported_state(config,task)
        if retained is not None:
            return retained
    from .lab_pilot import pilot_path
    path = pilot_path(config,task)
    return load(path) if path.is_file() else {}


def recorded_mode(config, task, state):
    opened = config['data_root']/'lab'/f'{task}-native-start.json'
    values = []
    if opened.is_file():
        receipt = load(opened)
        acknowledgement = receipt.get('acknowledgement') or {}
        values = [value for value in (receipt.get('input_mode'),acknowledgement.get('input_mode'),
                  acknowledgement.get('settings',{}).get('input_mode')) if value is not None]
    manifest = state.get('raw_save',{}).get('episode_manifest')
    if manifest and Path(manifest).is_file():
        values.append(episode_mode(load(Path(manifest))))
    if len(set(values))>1:
        raise ValueError('The native pilot input-mode provenance disagrees')
    return mode(values[0]) if values else 'leader' if opened.is_file() else None


def inherited_mode(config, task, seen=None):
    from .lab_attempts import registry
    seen = set() if seen is None else seen
    if task in seen:
        raise ValueError('Pilot replacement lineage is cyclic')
    seen.add(task)
    item = next((row for row in registry(config)['attempts'] if row['attempt_id']==task),None)
    if not item or item['kind'] not in ('component_pilot','motor_demonstration'):
        return None
    if item.get('input_mode') is not None:
        return mode(item['input_mode'])
    parent = saved_state(config,item['parent_attempt_id'])
    value = parent.get('input_mode') or recorded_mode(config,item['parent_attempt_id'],parent)
    return mode(value) if value is not None else inherited_mode(config,item['parent_attempt_id'],seen)


def selection(config, task, state=None):
    state = saved_state(config,task) if state is None else state
    bound,recorded = state.get('input_mode'),recorded_mode(config,task,state)
    if bound is not None:
        if recorded is not None and mode(bound)!=recorded:
            raise ValueError('The prepared pilot mode differs from its native recording provenance')
        return {'selected':mode(bound),'bound':True,'source':'prepared_attempt'}
    if recorded is not None:
        return {'selected':recorded,'bound':False,'source':'native_recording_provenance'}
    inherited = inherited_mode(config,task)
    return {'selected':inherited or 'leader','bound':False,
            'source':'replacement_lineage' if inherited is not None else 'original_leader_default'}


def requested(config, task, arguments, state):
    if set(arguments)-{'input_mode'}:
        raise ValueError('Pilot preparation accepts only explicit input_mode')
    current = selection(config,task,state)
    value = mode(arguments.get('input_mode',current['selected']))
    if (current['bound'] or current['source'] in ('replacement_lineage','native_recording_provenance')) and value!=current['selected']:
        raise ValueError('The prepared pilot or replacement input mode cannot be changed')
    return value


def recording_mode(config, task, dataset, arguments):
    state = saved_state(config,task)
    if state.get('input_mode') is None:
        raise ValueError('Prepare this pilot with an explicit input mode before native recording')
    prepared = selection(config,task,state)['selected']
    if state['studio_dataset_id']!=dataset or mode(arguments.get('input_mode',prepared))!=prepared:
        raise ValueError('Native recording must match the prepared pilot dataset and input mode')
    return prepared
