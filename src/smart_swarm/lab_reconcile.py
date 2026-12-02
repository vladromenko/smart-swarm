"""Read-only reconciliation of uncertain operations from authoritative project receipts."""
from .lab_domain import session_state
from .episode import load


def evidence(config, request):
    action, args = request['action'], request['arguments']
    if action in ('start_recording','finish_recording'):
        suffix = 'native-start' if action=='start_recording' else 'native-finish'
        path = config['data_root']/'lab'/f"{request['target_id']}-{suffix}.json"
        if path.exists():
            return {'native_request_receipt':load(path)}
    if action in ('capture_station','confirm_station'):
        from .lab_station import current
        name = 'station-views.json' if action=='capture_station' else 'station-profile.json'
        path = config['data_root']/'lab'/name
        if path.exists() and (action=='capture_station' or (current(config) and
                load(path)['geometry_revision']==args['framing_receipt_sha256'])):
            return {'station_receipt':load(path)}
    if action=='replace_attempt':
        from .lab_attempts import registry
        saved = next((row for row in registry(config)['attempts'] if row['parent_attempt_id']==request['target_id']),None)
        if saved:
            return {'replacement':saved}
    state = session_state(config, request['target_id'])
    if state is None:
        return None
    if action == 'start' and state['status'] in ('placement_recording','preparing','recording','prepared'):
        return {'project_state':state['status'],'original_task':request['target_id']}
    if action == 'mark':
        marker = state.get('markers',{}).get(args['phase'])
        mapping = {'assistance':'assistance','placement_outcome':'observed_placement_outcome','observed_change':'observed_change'}
        if marker and all(marker.get(mapping[key]) == value for key,value in args.items() if key!='phase'):
            return {'saved_marker':marker}
    if action == 'grant_relocation' and state.get('relocation_prompt_opened'):
        return {'prompt_opened':state['relocation_prompt_opened']}
    if action == 'start_mobile' and state.get('fleet_acknowledgement') and state.get('fleet_capture_id'):
        return {'native_capture_id':state['fleet_capture_id'],'acknowledgement':state['fleet_acknowledgement']}
    if action == 'predict' and state.get('decision'):
        return {'decision':state['decision'],'state':state['status']}
    if action == 'reveal' and state['status']=='complete' and state.get('observed_terminal_outcome')==args['outcome']:
        return {'saved_outcome':state['observed_terminal_outcome']}
    if action == 'close_incomplete' and state['status']=='incomplete':
        return {'reason':state['reason']}
    return None


def retain_uncertain_component(config, request):
    """Retain an unasserted recorder effect only after authoritative native idle readback."""
    task = request['target_id']
    if not task.startswith(('component-pilot-','motor-')) or request['action'] not in ('start_recording','finish_recording','stop_recording'):
        return None
    from .studio import native_status
    from .lab_pilot import pilot_path
    from .lab_pilot_save import refresh
    from .episode import atomic
    native = native_status(config)
    flags = ('recording_active','teleoperation_active','policy_active','native_arm_hardware_open','native_stop_check_required')
    if any(native.get(key) is not False for key in flags):
        return None
    path = pilot_path(config,task)
    if not path.exists():
        return None
    try:
        refresh(config,task)
    except ValueError:
        return None
    state = load(path)
    if state['status']=='complete':
        return None
    state.update(status='incomplete',observed_outcome='unknown',
        reason='Native operation outcome was unknown. Native controls are now idle; original effect remains unasserted.',
        uncertain_operation={'action':request['action'],'original_effect':'not_asserted','native_idle':True})
    atomic(path,state)
    return {'reconciled':True,'native_idle':True,'original_effect':'not_asserted','retained_attempt':task,
            'raw_save':state.get('raw_save')}
