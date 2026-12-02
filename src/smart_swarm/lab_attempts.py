"""Durable replacement lineage for technical failures, with fixed source splits."""
from copy import deepcopy
from .episode import atomic, load
from .physical_story_source import story_update

REVISION = 'smart-swarm-replacement-rule-v1'


def registry(config):
    path = config['data_root'] / 'lab/replacement-attempts.json'
    return load(path) if path.exists() else {'rule':REVISION,'attempts':[]}


def allocation_id(config, task):
    row = next((item for item in registry(config)['attempts'] if item['attempt_id']==task), None)
    return row['allocation_id'] if row else task


def kind(card):
    value = card.get('dataset_intent',card.get('collection_kind','development'))
    return {'technical_setup':'station','technical_operator_pilot':'component_pilot','technical_hardware_check':'technical_hardware_check',
            'human_motor_development':'motor_demonstration','event_memory':'study','paired_control':'paired_control'}.get(value,'development')


def replacement_card(original, item):
    card = deepcopy(original)
    key = 'story_id' if 'story_id' in card else 'task_id'
    card.update({key:item['attempt_id'],'allocation_id':item['allocation_id'],
                 'parent_attempt_id':item['parent_attempt_id'],'attempt_number':item['attempt_number']})
    return card


def replacement_reason(task, state, arguments):
    from .lab_motor import is_task as motor_task
    motor_retry = bool(motor_task(task) and state and state['status']=='complete' and state.get('observed_outcome')!='placement_succeeded')
    if state is None or state['status'] not in ('incomplete','rejected') and not motor_retry:
        raise ValueError('Only technical invalidity or a retained failed motor-development take permits another attempt')
    expected = 'motor_development_retry' if motor_retry else 'technical_invalidity'
    if arguments != {'reason_code':expected}:
        raise ValueError('Replacement requires the matching retained-attempt reason')
    return expected


@story_update
def replace(config, task, arguments):
    from .lab_domain import session_state
    from .lab_cards import all_cards
    from .lab_pilot import pilot_cards
    state = session_state(config,task)
    expected = replacement_reason(task,state,arguments)
    from .lab_technical import cards as technical_cards
    from .lab_motor import cards as motor_cards
    cards = [*all_cards(config),*pilot_cards(config),*technical_cards(config),*motor_cards(config)]
    card, = [row for row in cards if row.get('story_id',row.get('task_id'))==task]
    if card['split']=='test' and state.get('decision'):
        raise ValueError('A consumed held-out decision cannot be repeated for outcome selection')
    if card.get('plan_version'):
        from .lab_release import verify
        verify(config)
        release = load(config['data_root']/'lab/study-release.json')
        if release.get('replacement_rule') != REVISION:
            raise ValueError('The frozen study has no recorded replacement rule')
    current = registry(config)
    prior = next((item for item in current['attempts'] if item['parent_attempt_id']==task),None)
    if prior:
        return prior
    allocation = card.get('allocation_id',task)
    number = 2 + sum(item['allocation_id']==allocation for item in current['attempts'])
    item = {'attempt_id':f'{allocation}-attempt-{number}', 'allocation_id':allocation,
            'parent_attempt_id':task,'attempt_number':number,'source_group_id':card.get('source_group_id'),
            'split':card['split'],'kind':kind(card),'rule':REVISION,'technical_reason':state.get('reason'),'reason_code':expected}
    if item['kind'] in ('component_pilot','motor_demonstration'):
        from .lab_pilot_mode import selection
        prepared=selection(config,task)
        if prepared['source']!='original_leader_default':item['input_mode']=prepared['selected']
    current['attempts'].append(item)
    directory = config['data_root']/'lab'
    directory.mkdir(parents=True,exist_ok=True)
    atomic(directory/'replacement-attempts.json',current)
    return item
