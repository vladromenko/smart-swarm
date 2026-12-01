"""Expose the four existing SO101 component attempts without mobile dependencies."""
from .episode import atomic, load
from .studio import native_binding, native_request
from .attended_so101 import pilot_readiness


def base_cards(config=None):
    from .so101_pilot import prepare
    group = prepare(config)['scene_group_id'] if config else 'component-attended-session'
    return [{'api_version': 'homebrain.lab.v1', 'project_id': 'smart-swarm', 'task_id': f'component-pilot-{i}',
             'plan_revision': 'so101-component-v1', 'protocol_revision': 'robot-platform/1.0.0',
             'title': f'SO101 component placement {i} of 4', 'dataset_intent': 'technical_operator_pilot',
             'source_group_id': group, 'split': 'development',
             'required_robots': ['SO101'], 'ordered_cameras': ['so101-1/wrist','so101-1/top'],
             'setup': ['One cube and one open container within the verified table reach.',
                       'Restore the taped start and keep the final result visible until outcome confirmation.'],
             'setup_media': ['docs/setup/so101-pilot-layout.svg'], 'step': 'component_pilot',
             'instruction': 'Start native recording, demonstrate one placement, save, stop and confirm the actual outcome.',
             'native_control_profile': 'existing Studio selected manual or leader mode and STOP', 'outcomes': ['placement_succeeded','placement_failed','unknown'],
             'validation': 'Exact native saved episode, wrist/top order, mode-required calibration and observed assistance',
             'allowed_actions': ['start','start_recording','finish_recording','stop_recording','observe_pilot','review_pilot']}
            for i in range(1,5)]


def pilot_cards(config=None):
    cards = base_cards(config)
    if config:
        from .lab_attempts import registry, replacement_card
        for item in registry(config)['attempts']:
            if item['kind']=='component_pilot':
                original, = [row for row in cards if row['task_id']==item['allocation_id']]
                cards.append(replacement_card(original,item))
    return cards


def pilot_path(config, task):
    from .lab_motor import is_task, card
    if is_task(task):
        card(config,task)
        return config['data_root'] / 'lab' / f'{task}.json'
    if task not in {row['task_id'] for row in pilot_cards(config)}:
        raise ValueError('Unknown SO101 component attempt')
    return config['data_root'] / 'lab' / f'{task}.json'


def start(config, task, arguments=None):
    from .lab_pilot_mode import requested
    path = pilot_path(config,task)
    existing = load(path) if path.exists() else {}
    input_mode = requested(config,task,arguments or {},existing)
    if existing and (existing.get('input_mode') is not None or existing.get('raw_save')
            or existing['status'] in ('complete','incomplete','rejected')
            or (path.parent/f'{task}-native-start.json').exists()):
        return existing
    binding = native_binding(config,create=not bool(existing))
    if existing and existing['studio_dataset_id']!=binding['dataset_id']:
        raise ValueError('The retained pilot dataset binding changed')
    ready = pilot_readiness(config,input_mode)
    require_capture_readiness(ready,input_mode)
    from .lab_motor import is_task, card as motor_card
    card = motor_card(config,task) if is_task(task) else next(row for row in pilot_cards(config) if row['task_id']==task)
    if not is_task(task) and not card.get('parent_attempt_id'):
        previous = [config['data_root']/'lab'/f'component-pilot-{i}.json' for i in range(1,int(task.rsplit('-',1)[1]))]
        if any(not p.exists() or load(p)['status'] not in ('complete','incomplete','rejected') for p in previous):
            raise ValueError('Complete or retain the earlier allocated pilot attempts first')
    state = existing or prepared_state(config,task,binding,card)
    state['input_mode'] = input_mode
    state['attended_qualification'] = ready.get('attended_so101_check',{'current':False,'reason':'Qualification not supplied'})
    state['scientific_admission'] = 'pending_attended_qualification' if not state['attended_qualification']['current'] else 'pending_native_save'
    state['motor_training_eligible'] = False
    atomic(path, state)
    return state


def require_capture_readiness(ready, input_mode):
    if ready['status']=='READY_FOR_SO101_PILOT':
        return
    raw_leader = (input_mode=='leader' and ready['status']=='SOFTWARE_READY_AWAITING_ATTENDED_CHECK'
                  and ready.get('blocking_issues')==[] and ready.get('recording_reservation_available') is True)
    if not raw_leader:
        reason = '; '.join(ready.get('blocking_issues',[]))
        raise ValueError(reason or 'Complete the current attended SO101 '+input_mode+' check before recording')


def prepared_state(config, task, binding, card):
    records = native_request(config, f"/api/episodes/{binding['dataset_id']}?include_frames=false")
    return {'status':'placement_recording','studio_dataset_id':binding['dataset_id'],
            'preexisting_native_episode_ids':[row['id'] for row in records],'task_id':task,
            'task_kind':'motor_demonstration' if card.get('dataset_intent')=='human_motor_development' else 'component_pilot',
            'allocation_id':card.get('allocation_id',task),'source_group_id':card['source_group_id'],'split':card['split']}


def observe(config, task, args):
    from .lab_pilot_save import observe as observed
    return observed(config,task,args)


def present(config, card):
    from .lab_pilot_mode import selection
    state = load(pilot_path(config,card['task_id'])) if pilot_path(config,card['task_id']).exists() else {}
    task = card['task_id']
    input_mode = selection(config,task,state)
    start = config['data_root']/'lab'/f'{task}-native-start.json'
    finish = config['data_root']/'lab'/f'{task}-native-finish.json'
    step, actions, instruction = 'prepare',['start'],'Place one cube and an open carrier in both views, then prepare this attempt.'
    if state:
        step, actions, instruction = 'prepared',['start_recording','close_incomplete'],'Enable the prepared native '+input_mode['selected']+' control, then start recording.'
    if state and not input_mode['bound']:
        actions, instruction = ['start','close_incomplete'],'Choose and prepare the input mode for this retained pilot before enabling control.'
    if start.exists():
        step, actions, instruction = 'record',['finish_recording','close_incomplete'],'Perform the placement. Finish and save even if the action fails.'
    if finish.exists():
        step, actions, instruction = 'save',['refresh','stop_recording','close_incomplete'],'Native save requested. Keep the scene fixed until the saved episode is confirmed.'
    if state.get('raw_save'):
        step, actions, instruction = 'observe',['observe_pilot','review_pilot','close_incomplete'],'Confirm the actual saved outcome and assistance before resetting.'
    if state.get('status')=='complete':
        step, actions, instruction = 'review',['review_pilot'],'The outcome is saved. Validation determines retained or accepted status.'
    if state.get('status') in ('incomplete','rejected'):
        step, actions, instruction = 'retained',['review_pilot','replace_attempt'],'Original evidence is retained. Prepare a replacement only for technical failure.'
    return {**card,'step':step,'instruction':instruction,'allowed_actions':actions,
            'input_mode':input_mode['selected'],'input_mode_bound':input_mode['bound'],
            'control_preparation_allowed':input_mode['bound'] or start.exists()}
