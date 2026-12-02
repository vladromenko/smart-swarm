"""Immutable operator reset observations; these never gate native control or saving."""
from hashlib import sha256
import time
from pathlib import Path
from .contract import json_bytes
from .episode import atomic,load,sha

CHOICES = ('unknown','independent_manual_reset_before_group','same_existing_group')


def observe(config, task, arguments):
    from .lab_pilot_save import observe as capture_observation
    from .lab_motor import card
    choice = arguments.get('reset_group','unknown')
    if choice not in CHOICES:
        raise ValueError('Choose the actual group reset or unknown')
    result = capture_observation(config,task,{key:value for key,value in arguments.items() if key!='reset_group'})
    item = card(config,task)
    state_path = config['data_root']/'lab'/f'{task}.json'
    state = load(state_path)
    root = config['data_root']/'native-motor-intake/group-resets'
    root.mkdir(parents=True,exist_ok=True)
    record = {'schema':'native-motor-group-reset-observation-v1','actor':'operator',
        'annotation_unix_s':time.time(),'task_id':task,'source_group_id':item['source_group_id'],
        'split':item['split'],'reset_group':choice,'native_episode_id':state['native_episode_id'],
        'native_dataset_id':state['studio_dataset_id'],'native_save':state['raw_save']['recording'],
        'meaning':'Explicit operator observation, not inferred from image pixels or a new ID'}
    path = root/(sha256(json_bytes(record)+b'\n').hexdigest()+'.json')
    atomic(path,record)
    annotation = {'receipt':str(path),'sha256':sha(path),**record}
    bind_group(config,item,annotation)
    state['group_reset_observation'] = annotation
    atomic(state_path,state)
    return {**result,'group_reset_observation':annotation,'group_reset':group_reset(config,item['source_group_id'])}


def group_reset(config, group):
    path = config['data_root']/'native-motor-intake/group-resets'/f'{group}.json'
    if not path.exists():
        return {'independent_physical_reset_confirmed':False,'status':'pending_operator_reset_annotation'}
    reference = load(path)
    receipt_path = Path(reference['receipt'])
    receipt = load(receipt_path)
    if sha(receipt_path)!=reference['sha256'] or receipt['source_group_id']!=group:
        raise ValueError('Immutable group reset receipt changed')
    return {**reference,'independent_physical_reset_confirmed':True,'observation':receipt,
            'status':'operator_confirmed_independent_manual_reset_before_group'}


def bind_group(config, item, annotation):
    if annotation['reset_group']!='independent_manual_reset_before_group':
        return
    path = config['data_root']/'native-motor-intake/group-resets'/f"{item['source_group_id']}.json"
    if path.exists():
        previous = group_reset(config,item['source_group_id'])
        if previous['observation']['task_id']!=item['task_id']:
            raise ValueError('This group already has its original reset; select same_existing_group for later takes')
        return
    atomic(path,{key:annotation[key] for key in ('receipt','sha256')})
