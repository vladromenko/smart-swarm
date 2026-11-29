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
    if task not in {row['task_id'] for row in pilot_cards(config)}:
        raise ValueError('Unknown SO101 component attempt')
    return config['data_root'] / 'lab' / f'{task}.json'


def start(config, task):
    path = pilot_path(config, task)
    if path.exists():
        return load(path)
    binding = native_binding(config,create=True)
    ready = pilot_readiness(config)
    if ready['status'] != 'READY_FOR_SO101_PILOT':
        raise ValueError('Complete the current attended SO101 check before recording')
    records = native_request(config, f"/api/episodes/{binding['dataset_id']}?include_frames=false")
    card, = [row for row in pilot_cards(config) if row['task_id']==task]
    if not card.get('parent_attempt_id'):
        previous = [config['data_root']/'lab'/f'component-pilot-{i}.json' for i in range(1,int(task.rsplit('-',1)[1]))]
        if any(not p.exists() or load(p)['status'] not in ('complete','incomplete','rejected') for p in previous):
            raise ValueError('Complete or retain the earlier allocated pilot attempts first')
    state = {'status': 'placement_recording', 'studio_dataset_id': binding['dataset_id'],
             'preexisting_native_episode_ids': [row['id'] for row in records], 'task_id': task,
             'task_kind':'component_pilot','allocation_id':next(row for row in pilot_cards(config) if row['task_id']==task).get('allocation_id',task)}
    atomic(path, state)
    return state


def observe(config, task, args):
    from .lab_pilot_save import observe as observed
    return observed(config,task,args)


def present(config, card):
    from .so101_modes import selected
    state = load(pilot_path(config,card['task_id'])) if pilot_path(config,card['task_id']).exists() else {}
    task = card['task_id']
    start = config['data_root']/'lab'/f'{task}-native-start.json'
    finish = config['data_root']/'lab'/f'{task}-native-finish.json'
    step, actions, instruction = 'prepare',['start'],'Place one cube and an open carrier in both views, then prepare this attempt.'
    if state:
        step, actions, instruction = 'prepared',['start_recording','close_incomplete'],'Enable the approved native '+selected(config)+' control, then start recording.'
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
    return {**card,'step':step,'instruction':instruction,'allowed_actions':actions}
