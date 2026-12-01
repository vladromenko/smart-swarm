"""Productive SO101 development allocations over the existing native capture path."""
from hashlib import sha256
import re

from .contract import json_bytes
from .episode import atomic, load

PLAN = 'so101-native-motor-development-v1'
GROUP = 'motor_development'
KIND = 'motor_demonstration'


def is_task(task):
    return isinstance(task,str) and re.fullmatch(r'motor-(train|validation)-g\d{2}-t\d{2}(?:-attempt-\d+)?',task) is not None


def capture_task(task):
    return task.startswith('component-pilot-') or is_task(task)


def plan(config):
    groups = [{'source_group_id':f'motor-{split}-g{i:02d}','split':split,'takes':takes,
               'layout_rule':'A distinct documented reset/layout instance within the current verified pickup and box regions',
               'before_capture_required':'Retain both initial camera frames; group identity fixed before recording'}
              for split,total,takes in (('train',10,3),('validation',3,2)) for i in range(1,total+1)]
    heldout = [{'source_group_id':f'motor-evaluation-g{i:02d}','split':'test','consumed':False,
                'purpose':'Prospective attended motor evaluation; never used for fit, calibration or checkpoint selection'}
               for i in range(1,11)]
    record = {'schema':PLAN,'groups':groups,'prospective_evaluation':heldout,
              'target_successes':{'train':30,'validation':6},'imported_train_group':'motor-train-g01',
              'scope':'Development pilot allocation, not sufficiency or policy-success evidence'}
    path = config['data_root']/'collection-plans'/f'{PLAN}.json'
    if path.exists() and load(path)!=record:
        raise ValueError('The frozen motor source groups or splits changed')
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic(path,record)
    group_protocol(config)
    return record


def cards(config):
    allocation = plan(config)
    from .lab_attempts import registry,replacement_card
    result = [make_card(row,take) for row in allocation['groups'] for take in range(1,row['takes']+1)]
    for item in registry(config)['attempts']:
        if item['kind']=='motor_demonstration':
            original = next(row for row in result if row['task_id']==item['allocation_id'])
            result.append(replacement_card(original,item))
    return result


def make_card(row, take):
    split,group = row['split'],row['source_group_id']
    task = f'{group}-t{take:02d}'
    return {'api_version':'homebrain.lab.v1','project_id':'smart-swarm','task_id':task,
        'plan_revision':PLAN,'protocol_revision':'robot-platform/1.0.0',
        'title':f'SO101 motor development · {split} · group {group.rsplit("g",1)[1]} · take {take}/{row["takes"]}',
        'dataset_intent':'human_motor_development','source_group_id':group,'split':split,
        'required_robots':['SO101'],'ordered_cameras':['so101-1/wrist','so101-1/top'],
        'setup':['1: Cube in the current verified pickup region. 2: Open white box in its verified destination.',
                 '3: Withdraw the follower after release; keep the cube outcome visible in the top view.',
                 'Freeze this group before its first take; reset only between saved attempts.'],
        'setup_media':['docs/setup/so101-pilot-layout.svg'],'step':'motor_development',
        'instruction':'Prepare Physical Leader, record one complete placement, save and review actual outcome and assistance.',
        'native_control_profile':'existing Studio leader and native STOP',
        'outcomes':['placement_succeeded','placement_failed','unknown'],
        'validation':'Immutable native save, official export and reviewed motor-development admission; no scientific story credit',
        'allowed_actions':['start'],'layout':'One fixed verified scene; this group is a reset/session block, not a novel layout.','reset':'After save and outcome review, restore this group arrangement.',
        'original_source_import_only':group=='motor-train-g01'}


def card(config, task):
    matches = [row for row in cards(config) if row['task_id']==task]
    if len(matches)!=1:
        raise ValueError('Unknown frozen motor-development allocation')
    return matches[0]


def imported(config, task):
    from .native_motor_intake import records
    if not is_task(task) or not task.startswith('motor-train-g01-'):
        return None
    retained = sorted(records(config),key=lambda row:row['episode_id'])
    take = int(task.rsplit('t',1)[1])-1
    selected = [row for row in retained if row['review']['source_group_id']=='motor-train-g01']
    return selected[take] if take<len(selected) else None


def imported_state(config, task):
    value = imported(config,task)
    if value is None:
        return None
    return {'task_id':task,'task_kind':KIND,'status':'complete','studio_dataset_id':value['dataset_id'],
        'native_episode_id':value['episode_id'],'input_mode':value['segment']['native_export']['input_mode'],
        'motor_training_eligible':value['motor_training_eligible'],'motor_segment_admitted':value['motor_training_eligible'],'technical_integrity':value['technical_integrity'],
        'observed_outcome':value['review']['outcome'],'outcome_observation':value['review'],
        'raw_save':{'recording':{'episode_id':value['episode_id']},'import_receipt':value},
        'source_group_id':value['review']['source_group_id'],'split':value['review']['split'],
        'imported_ordinary_reference':True,'scientific_admission':'not_a_scientific_story'}


def present(config, item):
    from .lab_pilot import present as capture
    state = imported_state(config,item['task_id'])
    if state is not None:
        return {**item,'step':'review','instruction':'Existing ordinary demonstration retained. Review admission; do not record it again.',
                'allowed_actions':['review_pilot'],'input_mode':'leader','input_mode_bound':True,
                'control_preparation_allowed':False,'admission_status':state['raw_save']['import_receipt']['status']}
    if item['original_source_import_only']:
        return {**item,'step':'review','instruction':'Reserved for the three existing demonstrations; select the next prospective group.',
                'allowed_actions':[],'input_mode':'leader','input_mode_bound':False,'control_preparation_allowed':False}
    value = capture(config,item)
    if value['step']=='review':
        value['allowed_actions'] += ['review_motor_block']
        source = load(config['data_root']/'lab'/f"{item['task_id']}.json")
        if source.get('observed_outcome')!='placement_succeeded':
            value['allowed_actions'] += ['replace_attempt']
    return value


def review(config, task):
    from .studio import native_episode_snapshot
    state = imported_state(config,task)
    if state is not None:
        return state['raw_save']['import_receipt']
    path = config['data_root']/'lab'/f'{task}.json'
    state = load(path)
    if not state.get('raw_save') or not state.get('outcome_observation'):
        raise ValueError('Retain the completed native save and actual outcome before motor review')
    episode = config['studio_project']/'data'/state['studio_dataset_id']/'episodes'/state['native_episode_id']
    proof = native_episode_snapshot(episode/'episode.json')
    if proof != state['raw_save']['recording']:
        raise ValueError('The authoritative native save changed after outcome review')
    result = {'status':'raw_save_verified_pending_batch','motor_training_eligible':False,
        'scientific_eligible':False,'reason':'Exact closed native save retained; full validation and official export/admission run between collection blocks'}
    state.update(raw_save_integrity=proof,review=result,scientific_admission='not_a_scientific_story')
    atomic(path,state)
    return result


def admit_saved(config, task, export, storage_digest=None):
    from .native_motor_intake import review_episode,register
    path = config['data_root']/'lab'/f'{task}.json'
    state,item = load(path),card(config,task)
    observation = state['outcome_observation']
    record = review_episode(config,state['studio_dataset_id'],state['native_episode_id'],export,
        {'outcome':observation['outcome'],'assistance':observation['assistance'],
         'source_group_id':item['source_group_id'],'split':item['split'],'reset_id':task,
         'reviewer':'explicit_operator_observation','evidence':[observation], 'original_intent':'motor_development'},
        storage_digest=storage_digest)
    register(config,record)
    state.update(motor_training_eligible=record['motor_training_eligible'],motor_segment_admitted=record['motor_training_eligible'],motor_admission=record if record['motor_training_eligible'] else None,technical_integrity=record['technical_integrity'],
                 scientific_admission='not_a_scientific_story')
    state['review'] = {'status':record['status'],'motor_training_eligible':record['motor_training_eligible'],
                      'admission_receipt':record['receipt'],'scientific_eligible':False}
    atomic(path,state)
    return state['review']


def review_block(config):
    from .lab_pilot_save import consume_export
    from .physical_motor_prefix import export_storage_digest
    paths = sorted((config['data_root']/'lab').glob('motor-*.json'))
    pending = [load(path) for path in paths if is_task(path.stem) and (load(path).get('raw_save_integrity') or load(path).get('technical_integrity'))
               and load(path).get('raw_save') and not load(path).get('motor_admission')]
    exports,results = {},[]
    for state in pending:
        dataset = state['studio_dataset_id']
        if dataset not in exports:
            record = consume_export(config,state)
            exports[dataset] = record
            if record.get('status')=='verified':
                record['storage_digest'] = export_storage_digest(record['path'])
        record = exports[dataset]
        if record.get('status')=='verified':
            value = admit_saved(config,state['task_id'],record['path'],record['storage_digest'])
        else:
            value = {'status':'pending_export','motor_training_eligible':False,'reason':record.get('reason')}
        results.append({'task_id':state['task_id'],**value})
    return {'status':'reviewed_block','episodes':results,'training_launched':False}


def states(config):
    captured = [load(path) for path in (config['data_root']/'lab').glob('motor-*.json') if is_task(path.stem)]
    references = [imported_state(config,f'motor-train-g01-t{i:02d}') for i in range(1,4)]
    return captured+[value for value in references if value is not None]


def progress(config, scoped):
    from .native_motor_intake import records
    admitted = [row for row in records(config) if row['motor_training_eligible']]
    counts = {split:sum(row['review']['split']==split for row in admitted) for split in ('train','validation')}
    result = {**scoped,'admitted_motor_demonstrations':len(admitted),'admitted_story':0,
        'train_successes_admitted':counts['train'],'validation_successes_admitted':counts['validation'],
        'remaining_successes':{'train':max(0,30-counts['train']),'validation':max(0,6-counts['validation'])},
        'frozen_test_groups':10,'frozen_test_groups_completed':0,
        'pending_annotation':sum(row['status'] in ('retained_pending_annotation','retained_pending_group_reset') for row in records(config)),
        'admitted_source_groups':{split:len({row['review']['source_group_id'] for row in admitted if row['review']['split']==split}) for split in counts},
        'allocation_scope':'Motor development only; prospective held-out evaluation unconsumed'}
    return result


def card_views(config):
    from .episode import sha
    path = config['data_root']/'native-motor-intake/card-views/current.json'
    if not path.is_file():
        return []
    record,digest = load(path),sha(path)
    return [{**{k:v for k,v in row.items() if k!='file'},
             'url':f'/api/lab/v1/motor-card-views/{digest}/{row["role"]}'} for row in record['views']]


def instructions(config, item):
    from .native_motor_intake import records
    imported_count = len(records(config))
    return {'language':'ru','task':'Перенести кубик в открытую белую коробку',
        'purpose':'Моторный набор разработки SO101: зрение, захват, перенос, отпускание и отвод. Это не полная история трёх роботов.',
        'robot_input':'SO101 · Physical Leader',
        'positions':['1 — место кубика справа: та же проверенная зона захвата, без новых координат робота.',
                     '2 — открытая белая коробка слева; не двигайте её во время записи.',
                     '3 — пример отведённой руки после отпускания; метка на изображении, не команда положения.'],
        'camera_roles':['Top: кубик, коробка, отпускание и конечное содержимое.',
                        'Wrist: подход и захват при движении; в текущей отведённой позе содержимое коробки не видно.'],
        'start':'Start control → Start recording. Двигайте Leader после появления свежих записываемых кадров.',
        'finish':'Один перенос: захватить, перенести, отпустить, отвести. Finish and save или штатное окончание эпизода; дождитесь сохранения.',
        'outcomes':['placement_succeeded — кубик в коробке после отвода','placement_failed — перенос не удался','unknown — результат не виден'],
        'assistance':'Укажите attended_native_motion, manual_scene_assistance либо unknown по фактической попытке.',
        'reset':'Перед новой группой завершить прошлый блок, вручную вернуть кубик к метке 1 при неподвижной коробке и сохранить начальные кадры новой сессии. Между дублями той же группы вернуть кубик туда же. Это блоки сброса в одной сцене, а не разные планировки.',
        'allocation':{'source_group_id':item['source_group_id'],'split':item['split'],'task_id':item['task_id'],
                      'group_unit':'reset/session block in one fixed scene','layout_generalization_claim':False},
        'remaining':'План: 30 успешных train в 10 группах + 6 validation в 3 группах. Три старые записи зарезервированы в train-g01; повторять их не нужно.',
        'existing_references':imported_count,'scientific_history':False}


def review_action(config, task, name):
    return review(config,task) if name=='review_pilot' else review_block(config)


def group_protocol(config):
    record = {'schema':'native-motor-group-protocol-v1','frozen_allocation':PLAN,
        'unit':'reset_session_block_in_one_fixed_scene','layout_generalization_claim':False,
        'positions':'The same numbered verified pickup, box and withdrawal reference regions apply to every card.',
        'before_new_group':['Close the previous block and retain its saved episodes.',
            'Manually restore the cube at marker 1 with the box at marker 2; retain fresh initial native camera frames.',
            'Begin a new native capture session under the already allocated group and split.'],
        'within_group':'Reset the cube between takes without changing the box; repeated takes belong to the same group.',
        'independence':'A new ID alone does not demonstrate a distinct reset. Initial images and reset lineage remain review evidence; no novel-layout claim.',
        'legacy_group':'G01 contains all three same-scene historical demonstrations conservatively, without claiming three independent layouts.',
        'heldout':'Validation/test use new native sessions and reset observations; never duplicate train takes, frames or select checkpoints using test.'}
    path = config['data_root']/'collection-plans/native-motor-group-protocol-v1.json'
    if path.exists() and load(path)!=record:
        raise ValueError('The motor group protocol clarification changed')
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic(path,record)
    return {**record,'sha256':sha256(path.read_bytes()).hexdigest()}


def group_definition(config, review, observed):
    if not review['source_group_id'].startswith('motor-'):
        return None
    from .lab_motor_reset import group_reset
    protocol = group_protocol(config)
    reset = group_reset(config,review['source_group_id'])
    first = observed[0]
    return {'protocol':protocol,'source_group_id':review['source_group_id'],'split':review['split'],
        'reset_lineage_id':review['reset_id'],'layout_generalization_claim':False,
        'initial_camera_frames':{role:{key:value[key] for key in ('path','sha256','timestamp_ns') if key in value}
                                 for role,value in first.get('cameras',{}).items()},
        'reset_evidence_status':'retrospective_same_scene_group' if review['source_group_id']=='motor-train-g01' else reset['status'],
        'independent_physical_reset_confirmed':reset['independent_physical_reset_confirmed'],
        'operator_reset_receipt':reset}


def motor_action(config, task, name, args):
    if name=='observe_pilot':
        from .lab_motor_reset import observe
        return observe(config,task,args)
    return review_action(config,task,name)
