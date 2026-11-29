"""Separate causal RGB features from supervision and never prepare final-test inputs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import torch
from .contract import json_bytes
from .episode import atomic, load, sha
from .evidence_inputs import clip, runtime_signature
from .primary_inputs import primary_policy_view
from .temporal_evidence import FrozenVision


def eligible(corpus, technical):
    records, owners = [],{}
    for original in corpus['records']:
        row = dict(original)
        group, split = row['scene_group_id'],row['split']
        if owners.setdefault(group,split)!=split:
            raise ValueError('Evidence source group crosses splits')
        if split in ('train','validation'):
            if technical:
                row['story_id'] = row['world_episode_id']
                row['labels'] = {key:row[key] for key in ('settled_placement','relocation_assignment','terminal')}
            records.append(row)
    if not all(any(r['split']==split for r in records) for split in ('train','validation')):
        raise ValueError('INSUFFICIENT_DATA. Evidence requires independent admitted train and validation histories')
    if len({r['story_id'] for r in records})!=len(records):
        raise ValueError('Repeated evidence history identity')
    return records


def features_for(row, encoder, technical):
    from .physical_evidence_dataset import policy_view
    source = Path(row['path'])
    manifest = load(source/'manifest.json')
    if technical and manifest.get('run_mode') not in ('mujoco','fixture'):
        raise ValueError('Technical evidence recipe only accepts labelled simulation/replay fixtures')
    context = primary_policy_view(source) if technical else policy_view(row)
    with context as scoped:
        signature = sha256(json_bytes(runtime_signature(scoped))).hexdigest()
        clips = [clip(scoped,agent) for agent in ('so101-1','tank-1')]
        with torch.inference_mode():
            features = [encoder(value).clone() if value is not None else None for value in clips]
        if list((scoped/'evaluator_truth').glob('*')) or list((scoped/'training_labels').glob('*')):
            raise ValueError('Supervision leaked into the causal feature reader')
    return {'arm':features[0],'tank':features[1],'permitted_input_sha256':signature}


def prepare(corpus, output, weights, *, technical=False):
    torch.set_num_threads(2)
    records = eligible(load(corpus),technical)
    encoder = FrozenVision(weights)
    output.mkdir(parents=True,exist_ok=False)
    features = {row['story_id']:features_for(row,encoder,technical) for row in records}
    torch.save(features,output/'features.pt')
    fields = ('story_id','scene_group_id','split','labels','variant','family','resolvable')
    labels = [{key:row[key] for key in fields if key in row} for row in records]
    atomic(output/'supervision.json',{'namespace':'training_or_evaluation_only','records':labels})
    report = {'schema':'smart-swarm-evidence-preparation-v1','technical_only':technical,'source_corpus_sha256':sha(corpus),
        'encoder_sha256':sha(weights),'features_sha256':sha(output/'features.pt'),
        'supervision_sha256':sha(output/'supervision.json'),'records':len(records),
        'histories_by_split':dict(Counter(row['split'] for row in records)),
        'unique_permitted_inputs_by_split':{split:len({features[r['story_id']]['permitted_input_sha256']
            for r in records if r['split']==split}) for split in ('train','validation')},
        'independent_groups_by_split':{split:len({r['scene_group_id'] for r in records if r['split']==split})
                                      for split in ('train','validation')},
        'label_coverage':{key:dict(Counter((r['labels'][key] or 'unknown') for r in records))
                          for key in ('settled_placement','relocation_assignment','terminal')},
        'runtime_reader':'primary_policy_view with role-scoped RGB only','final_test_inputs_opened':0,
        'complete_input_invariance':audit_pairs(records,features)}
    atomic(output/'preparation.json',report)
    return report


def audit_pairs(records, features):
    pairs = {}
    for row in records:
        if row.get('variant') in ('F6-contained','F6-surface'):
            pairs.setdefault(row['scene_group_id'],[]).append(row['story_id'])
    checked = 0
    for group,identifiers in pairs.items():
        if len(identifiers)!=2:
            raise ValueError('Indistinguishable technical control is missing its paired history')
        first,second = [features[key] for key in identifiers]
        if first['permitted_input_sha256']!=second['permitted_input_sha256']:
            raise ValueError('Complete private state, transcript, history, grants or metadata differs in F6')
        for key in ('arm','tank'):
            a,b = first[key],second[key]
            if (a is None)!=(b is None) or (a is not None and not torch.equal(a,b)):
                raise ValueError('F6 private visual features differ')
        checked += 1
    return {'matched_pairs':checked,'runtime_reader_receives_hidden_truth':False,'coupled_seed':3}


def prepared(directory):
    report = load(directory/'preparation.json')
    for name in ('features','supervision'):
        path = directory/('features.pt' if name=='features' else 'supervision.json')
        if sha(path)!=report[f'{name}_sha256']:
            raise ValueError('Prepared evidence identity changed')
    return report,load(directory/'supervision.json')['records'],torch.load(directory/'features.pt',weights_only=True)
