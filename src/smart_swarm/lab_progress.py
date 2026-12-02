"""Scoped progress from raw save and validation receipts, with replacement accounting."""
from .episode import load
from .lab_attempts import registry
from pathlib import Path

TARGETS = {'motor_development':36,'component_pilot':4,'development':24,'study':320,'paired_control':48}


def scope_of(state):
    if state.get('task_kind')=='motor_demonstration':
        return 'motor_development'
    if state.get('task_kind')=='component_pilot':
        return 'component_pilot'
    card = state.get('card',{})
    return {'event_memory':'study','paired_control':'paired_control'}.get(card.get('collection_kind'),'development')


def states(config):
    root = config['data_root']
    story = [load(path) for path in (root/'physical-stories').glob('*/trial.json')]
    pilot = [load(path) for path in (root/'lab').glob('component-pilot-*.json')]
    from .lab_motor import states as motor_states
    return reviewed(config,story) + [{**row,'task_kind':'component_pilot'} for row in pilot if row.get('task_id') and row.get('status')] + motor_states(config)


def reviewed(config, rows):
    path = config['data_root']/'lab/corpus-progress.json'
    receipt = load(path) if path.exists() else {}
    corpus = receipt.get('evidence_manifest')
    admitted = {row['story_id']:row for row in load(Path(corpus))['records']} if corpus else {}
    prefixes = receipt.get('motor_manifest')
    motors = load(Path(prefixes))['prefixes'] if prefixes else []
    motor_ids = {row['native_export']['source_frame_manifest_sha256'] for row in motors}
    result = []
    for row in rows:
        identifier = row.get('card',{}).get('story_id')
        valid = admitted.get(identifier,{})
        outcomes = valid.get('attended_placement_outcomes',{}).values()
        proof = row.get('native_story_validation',{})
        result.append({**row,'scientific_admission':'admitted_history' if valid else row.get('scientific_admission'),
                       'valid_failed_story':bool(valid) and 'placement_failed' in outcomes,
                       'motor_segment_admitted':proof.get('frames_sha256') in motor_ids})
    return result


def saved_identity(row):
    saved = row.get('raw_save',{}).get('recording') or row.get('staged_studio_recording')
    if saved:
        return row.get('studio_dataset_id'), saved['episode_id']
    if row.get('native_episode_id') and row.get('native_story_validation'):
        return row.get('studio_dataset_id'),row['native_episode_id']
    return None


def tally(rows, scope, replacements):
    native = {saved_identity(row) for row in rows if saved_identity(row) is not None}
    terminal = ('complete','incomplete','rejected')
    return {'contract_version':'homebrain.lab.v1','scope':scope,'attempts':len(rows),'saved_raw':len(native),
            'technically_valid':sum(bool(row.get('technical_integrity') or row.get('native_story_validation')) for row in rows),
            'admitted_story':sum(row.get('scientific_admission')=='admitted_history' for row in rows),
            'successful_unassisted_motor':sum(row.get('motor_segment_admitted') is True for row in rows),
            'assisted':sum(row.get('outcome_observation',{}).get('assistance')=='manual_scene_assistance' for row in rows),
            'valid_failures':sum(row.get('valid_failed_story') or row.get('scientific_admission')=='valid_failed_pilot' for row in rows),
            'unknown':sum(row.get('observed_outcome',row.get('observed_terminal_outcome'))=='unknown' for row in rows),
            'pending':sum(row['status'] not in terminal for row in rows),
            'incomplete':sum(row['status'] in ('incomplete','rejected') for row in rows),
            'denominators':{'allocation_targets':TARGETS.get(scope)},
            'source_groups':{'attempted':len({row.get('card',{}).get('source_group_id',row.get('source_group_id',row.get('allocation_id'))) for row in rows}),
                             'consumed_test_deficits':sum(row['status'] in ('incomplete','rejected') and consumed_test(row) for row in rows),
                             'outstanding_replacements':sum(row['status'] in ('incomplete','rejected')
                                and not consumed_test(row)
                                and row.get('task_id',row.get('card',{}).get('story_id')) not in replacements for row in rows)}}


def consumed_test(row):
    return bool(row.get('card',{}).get('split')=='test' and row.get('decision'))


def progress(config, scope='all'):
    if scope not in (*TARGETS,'all'):
        raise ValueError('Unknown collection progress scope')
    rows = states(config)
    replaced = {item['parent_attempt_id'] for item in registry(config)['attempts']}
    scoped = {name:tally([row for row in rows if scope_of(row)==name],name,replaced) for name in TARGETS}
    from .lab_motor import progress as motor_progress
    scoped['motor_development'] = motor_progress(config,scoped['motor_development'])
    if scope!='all':
        return scoped[scope]
    total = tally(rows,'all',replaced)
    total['source_groups']['scopes'] = scoped
    total['denominators'] = TARGETS
    return total


def next_task(config, cards):
    by_task = {row.get('task_id',row.get('card',{}).get('story_id')):row for row in states(config)}
    def priority(card):
        state = by_task.get(card.get('task_id',card.get('story_id')))
        if state and state['status'] not in ('complete','incomplete','rejected'):
            return 0
        return 1 if not state and card.get('parent_attempt_id') else 2 if not state else 3
    ordered = sorted((card for card in cards if not card.get('original_source_import_only')),key=priority)
    for card in ordered:
        identifier = card.get('task_id',card.get('story_id'))
        state = by_task.get(identifier)
        if state is None or state['status'] not in ('complete','incomplete','rejected'):
            return {'task_id':identifier,'reason':'Resume the retained attempt' if state else 'Next unrecorded allocation',
                    'coverage_gap':card.get('family') or ('Native motor demonstration collection' if card.get('dataset_intent')=='human_motor_development' else 'Component pilot'),'split':card['split'],
                    'allocation_id':card.get('allocation_id',identifier),'parent_attempt_id':card.get('parent_attempt_id'),
                    'attempt_number':card.get('attempt_number',1)}
    return {'task_id':None,'reason':'Review technical deficits and permitted replacements before expansion'}
