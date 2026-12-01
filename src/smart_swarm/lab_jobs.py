"""Versioned scientific job recipes admitted through the installed compute interface."""
from pathlib import Path
from .episode import load


def recipes():
    return {'version':'smart-swarm-jobs-v1', 'compute_owner':'Homebrain integration owner', 'recipes':[
        {'id':'native-act-fit-v1','purpose':'native motor learning','model':'ACT','data':'verified physical prefix train/validation groups',
         'source':'hardware','camera_order':['wrist','top'],'updates_cap':5000,'wall_seconds_cap':7200,
         'minimum_source_groups':10,'compute_profile':'existing native CPU-only reservation',
         'entrypoint':['scripts/train_physical_motor.py','--model','act'],'status':'requires_admitted_data'},
        {'id':'native-smolvla-fit-v1','purpose':'native motor learning','model':'SmolVLA','data':'same admitted native motor cohort',
         'source':'hardware','camera_order':['wrist','top'],'updates_cap':2000,'wall_seconds_cap':7200,
         'minimum_source_groups':10,'compute_profile':'existing native CPU-only reservation',
         'entrypoint':['scripts/train_physical_motor.py','--model','smolvla'],'status':'requires_verified_initialization_and_data'},
        {'id':'visual-evidence-adaptation-v1','purpose':'native visual evidence adaptation','model':'causal GRU event-only and event-plus-reveal heads',
         'data':'reviewed role-scoped native histories, train/validation groups and masked unknown labels',
         'compute_profile':'separate existing native CPU reservation','updates_cap':120,'wall_seconds_cap':1800,
         'entrypoint':['scripts/train_visual_evidence.py'],'resumable':True,'status':'requires_admitted_native_train_validation'},
        {'id':'native-act-reload-smoke-v1','purpose':'technical checkpoint/resume smoke; no competence claim','model':'ACT',
         'updates_cap':4,'wall_seconds_cap':180,'entrypoint':['scripts/train_physical_motor.py','--technical'],
         'status':'technical_replay_only'},
        {'id':'simulation-motor-evaluation-v1','purpose':'simulation closed-loop evaluation','model':'ACT or SmolVLA',
         'data':'matching simulator inputs and execution profile','compute_profile':'existing native compute/render admission',
         'entrypoint':['smart-swarm','evaluate','--protocol','motor-pilot'],'status':'requires_matching_source_and_checkpoint_profile'},
        {'id':'physical-evaluation-v1','purpose':'attended physical motor and memory evaluation','data':'fresh frozen source allocations',
         'compute_profile':'native policy ownership and STOP plus allocated inference',
         'status':'requires_attended_station_and_native_checkpoint_qualification'}]}


def motor_eligibility(record):
    from .physical_motor_dataset import check_segments
    check_segments(record['prefixes'], technical=False)
    groups = {row['scene_group_id'] for row in record['prefixes'] if row['split']=='train'}
    validation = {row['scene_group_id'] for row in record['prefixes'] if row['split']=='validation'}
    counts = {split:sum(row['split']==split for row in record['prefixes']) for split in ('train','validation')}
    bounded = bool(record.get('motor_cohort_plan'))
    ready = (len(groups)>=10 and len(validation)>=3 and counts['train']>=30 and counts['validation']>=6) if bounded else len(groups)>=10 and bool(validation)
    return {'eligible':ready,'train_source_groups':len(groups),'validation_source_groups':len(validation),
            'episodes_by_split':counts,'required':{'train_groups':10,'validation_groups':3,'train_successes':30,'validation_successes':6} if bounded else None,
            'reason':None if ready else 'INSUFFICIENT_DATA. Complete the frozen motor groups and separate validation; no automatic requirement reduction.'}


def submit_motor(config, args):
    if args['recipe_id']=='visual-evidence-adaptation-v1':
        return submit_evidence(config,args)
    import subprocess
    import sys
    from uuid import uuid4
    from .episode import sha
    from .physical_motor_dataset import publish
    from .training import ROOT
    record = publish(config)
    eligibility = motor_eligibility(record)
    if not eligibility['eligible']:
        raise ValueError(eligibility['reason'])
    chosen, = [recipe for recipe in recipes()['recipes'] if recipe['id'] == args['recipe_id']]
    if chosen['id'] not in ('native-act-fit-v1','native-smolvla-fit-v1'):
        raise ValueError('This job recipe has no admitted execution yet')
    corpus = Path(record['manifest'])
    if args['corpus_sha256'] != sha(corpus):
        raise ValueError('The native corpus changed after job review')
    from .lab_job_control import output_root,directory
    output = directory(config,args['resume_run_id']) if args.get('resume_run_id') else output_root(config)/('native-motor-'+uuid4().hex[:12])
    if not output.name.startswith('native-motor-'):raise ValueError('Resume requires an owned native motor run')
    command = motor_command(config,chosen,corpus,output,bool(args.get('resume_run_id')))
    subprocess.run(command, check=True, timeout=chosen['wall_seconds_cap']+30)
    return {'run_receipt':str(output/'run.json'), 'status':load(output/'run.json')['status']}


def submit_evidence(config, args):
    import subprocess
    from uuid import uuid4
    from .episode import sha
    from .physical_evidence_dataset import publish
    from .evidence_adaptation_data import eligible
    from .training import ROOT
    corpus = publish(config)
    eligible(corpus,False)
    manifest = Path(corpus['manifest'])
    if args['corpus_sha256']!=sha(manifest):
        raise ValueError('The admitted evidence corpus changed after review')
    from .lab_job_control import output_root,directory
    output=directory(config,args['resume_run_id']) if args.get('resume_run_id') else output_root(config)/('visual-evidence-'+uuid4().hex[:12])
    if not output.name.startswith('visual-evidence-'):raise ValueError('Resume requires an owned visual evidence run')
    runtime = runtime_for(config)
    weights = Path(config.get('evidence_encoder') or load(ROOT/'configs/evidence-pilot.json')['frozen_weights'])
    if not weights.is_file():
        raise ValueError('Configure the verified local frozen evidence encoder before adaptation')
    command = [runtime,str(ROOT/'scripts/train_visual_evidence.py'),'--corpus',str(manifest),'--weights',str(weights),
               '--data',str(output.with_suffix('.data')),'--output',str(output),'--updates','120','--wall-seconds','1800']
    if args.get('resume_run_id'):command.append('--resume')
    subprocess.run(command,check=True,timeout=1830)
    return {'run_receipt':str(output/'run.json'),'status':load(output/'run.json')['status']}


def local_training(config):
    from .training import ROOT
    path = Path(config.get('training_config',ROOT/'configs/training.json'))
    return load(path) if path.is_file() else {}


def runtime_for(config):
    runtime = config.get('training_runtime') or config.get('explorer_python') or local_training(config).get('runtime')
    if not runtime or not Path(runtime).is_file():
        raise ValueError('Configure the existing compatible LeRobot training_runtime explicitly')
    return str(runtime)


def motor_command(config, chosen, corpus, output, resume):
    from .training import ROOT
    model = 'act' if chosen['model']=='ACT' else 'smolvla'
    command = [runtime_for(config),str(ROOT/'scripts/train_physical_motor.py'),'--model',model,'--corpus',str(corpus),
        '--output',str(output),'--updates',str(chosen['updates_cap']),'--wall-seconds',str(chosen['wall_seconds_cap'])]
    if resume:
        command.append('--resume')
    weights = local_training(config).get('weights',{})
    if model=='act':
        from .native_act_profile import inspect
        if not weights.get('act'):
            raise ValueError('Configure training_config with the reviewed native Studio ACT checkpoint')
        inspect(weights['act'])
        command += ['--weights',weights['act']]
    if model=='smolvla':
        if not all(weights.get(key) and Path(weights[key]).is_dir() for key in ('smolvla','vision_language_backbone')):
            raise ValueError('Configure training_config with the verified local SmolVLA and backbone caches')
        command += ['--weights',weights['smolvla'],'--backbone',weights['vision_language_backbone']]
    return command
