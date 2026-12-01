"""Reviewed ordinary native demonstrations, independent of scientific story admission."""
from hashlib import sha256
from pathlib import Path
import re

from .contract import json_bytes
from .episode import atomic, load, rows, sha
from .physical_motor_prefix import official_prefix

SCHEMA = 'smart-swarm-native-demonstration-admission-v1'
REVIEW_FIELDS = {'outcome','assistance','source_group_id','split','reset_id','reviewer','evidence','original_intent'}


def location(config, dataset, episode):
    if not re.fullmatch(r'ds_[a-zA-Z0-9_]+',dataset) or not re.fullmatch(r'ep_[a-zA-Z0-9_]+',episode):
        raise ValueError('Native demonstration identity is invalid')
    root = config['studio_project'].resolve()/'data'
    result = (root/dataset/'episodes'/episode).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Native demonstration leaves the original Studio data root')
    return result


def checked_review(review):
    if set(review)!=REVIEW_FIELDS or review['split'] not in ('train','validation'):
        raise ValueError('Motor-development admission needs an explicit immutable review and development split')
    if review['outcome'] not in ('placement_succeeded','placement_failed','unknown'):
        raise ValueError('Unknown observed outcome')
    if review['assistance'] not in ('attended_native_motion','none','manual_scene_assistance','unknown'):
        raise ValueError('Unknown observed assistance')
    if review['original_intent'] not in ('ordinary_human_demonstration','motor_development'):
        raise ValueError('Technical checks cannot become demonstrations through this intake')
    for key in ('source_group_id','reset_id','reviewer'):
        if not isinstance(review[key],str) or not review[key].strip():
            raise ValueError('Admission needs the real group, reset and reviewer')
    if not review['evidence']:
        raise ValueError('Admission needs retained source evidence')
    return dict(review)


def validate_source(config, dataset, episode, export, storage_digest):
    from .studio import validate_story_episode
    source = location(config,dataset,episode)
    metadata = load(source/'episode.json')
    protocol = metadata.get('recording_protocol','')
    if (metadata.get('source')!='hardware' or metadata.get('test_only') or metadata.get('status')!='complete'
            or 'technical' in protocol or 'technical_hardware_check' in metadata.get('task','')):
        raise ValueError('Only complete ordinary hardware demonstrations are eligible for review')
    proof = validate_story_episode(config,source)
    observed = rows(source/'frames.jsonl')
    if len(observed)!=metadata.get('frames') or len(observed)<30:
        raise ValueError('Native episode is incomplete or too short')
    binding = official_prefix(export,source,0,len(observed),storage_digest=storage_digest)
    return source,metadata,proof,binding,observed


def movement(observed):
    spans = [max(row['observation.state'][index] for row in observed)-min(row['observation.state'][index] for row in observed)
             for index in range(6)]
    return {'measured_state_spans':spans,'units':['degrees']*5+['percent_calibrated_range'],
            'nonstationary':max(spans[:5])>=1. and spans[5]>=1.,
            'criterion':'At least one measured arm span >=1 degree and gripper span >=1 calibrated percent; not placement success by itself'}


def write_receipt(config, record):
    root = config['data_root']/'native-motor-intake'
    digest = sha256(json_bytes(record)+b'\n').hexdigest()
    path = root/'receipts'/f'{digest}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        atomic(path,record)
    if sha(path)!=digest:
        raise ValueError('Immutable admission receipt changed')
    return {'receipt':str(path),'sha256':digest,**record}


def review_episode(config, dataset, episode, export, review, *, storage_digest=None):
    review = checked_review(review)
    source,metadata,proof,binding,observed = validate_source(config,dataset,episode,Path(export).absolute(),storage_digest)
    motion = movement(observed)
    eligible = motion['nonstationary'] and review['outcome']=='placement_succeeded' and review['assistance'] in ('attended_native_motion','none')
    from .lab_motor import group_definition
    definition = group_definition(config,review,observed)
    eligible = eligible and reset_eligible(review,definition)
    count = len(observed)
    segment = {'story':f'native-{episode}','scene_group_id':review['source_group_id'],'split':review['split'],
        'native_episode':episode,'native_frame_manifest_sha256':sha(source/'frames.jsonl'),
        'frame_index_start_inclusive':observed[0]['frame_id'],'frame_index_end_inclusive':observed[-1]['frame_id'],
        'sample_count':count,'episode_row_start':0,'episode_row_stop_exclusive':count,
        'camera_order':['wrist','top'],'outcome':review['outcome'],'outcome_source':review['reviewer'],
        'end_boundary':'complete_native_demonstration','quality':'reviewed_motor_development','native_export':binding}
    record = {'schema':SCHEMA,'dataset_id':dataset,'episode_id':episode,'source_kind':'ordinary_native_demonstration',
        'original_episode_metadata_sha256':sha(source/'episode.json'),'source_manifest_sha256':sha(source/'frames.jsonl'),
        'review':review,'technical_integrity':proof,'segment':segment,'motion_evidence':motion,'motor_training_eligible':eligible,
        'status':'admitted_motor_development' if eligible else 'excluded_stationary' if not motion['nonstationary'] else 'retained_pending_annotation' if review['assistance']=='unknown'
                 else 'retained_pending_group_reset' if not reset_eligible(review,definition) else 'retained_failed_or_assisted','scientific_story_eligible':False,'held_out_study_eligible':False}
    record['group_definition'] = definition
    return write_receipt(config,record)


def register(config, receipt):
    from fcntl import flock, LOCK_EX
    root = config['data_root']/'native-motor-intake'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'index.lock').open('a') as lock:
        flock(lock,LOCK_EX)
        path = root/'index.json'
        record = load(path) if path.exists() else {'schema':SCHEMA,'episodes':{}}
        identity = receipt['source_manifest_sha256']
        prior = record['episodes'].get(identity)
        if prior and (prior['source_group_id']!=receipt['review']['source_group_id'] or prior['split']!=receipt['review']['split']):
            raise ValueError('An original source cannot change frozen group or split')
        record['episodes'][identity] = {'receipt':receipt['receipt'],'sha256':receipt['sha256'],
            'source_group_id':receipt['review']['source_group_id'],'split':receipt['review']['split']}
        atomic(path,record)
    return receipt


def records(config):
    path = config['data_root']/'native-motor-intake/index.json'
    entries = load(path)['episodes'] if path.exists() else {}
    result = []
    for identity,entry in entries.items():
        receipt = Path(entry['receipt'])
        if sha(receipt)!=entry['sha256']:
            raise ValueError('Admission receipt changed after review')
        record = load(receipt)
        checked_review(record['review'])
        eligible = record['motion_evidence']['nonstationary'] and record['review']['outcome']=='placement_succeeded' and record['review']['assistance'] in ('attended_native_motion','none')
        eligible = eligible and reset_eligible(record['review'],record.get('group_definition'))
        if record['schema']!=SCHEMA or record['motor_training_eligible'] is not eligible:
            raise ValueError('Admission flag is inconsistent with its reviewed outcome and assistance')
        if record['review']['source_group_id']!=entry['source_group_id'] or record['review']['split']!=entry['split']:
            raise ValueError('Admission changed its frozen source group or split')
        source = location(config,record['dataset_id'],record['episode_id'])
        if sha(source/'frames.jsonl')!=identity or sha(source/'episode.json')!=record['original_episode_metadata_sha256']:
            raise ValueError('Admitted native source changed after review')
        result.append({**record,'receipt':str(receipt),'sha256':entry['sha256']})
    return result


def inventory(config):
    accepted,rejected = [],[]
    for record in records(config):
        if record['motor_training_eligible']:
            accepted.append(record['segment'])
        else:
            rejected.append({'story':record['episode_id'],'status':record['status'],'reason':record['review']['assistance']})
    return accepted,rejected


def reset_eligible(review, definition):
    return review['original_intent']!='motor_development' or bool(definition and definition['independent_physical_reset_confirmed'])
