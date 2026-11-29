"""List, inspect and cancel owned research runs; native admission remains authoritative."""
import hashlib
import re
from pathlib import Path
from .episode import atomic,load

PATTERN=r'(native-motor|visual-evidence)-[a-f0-9]{12}'
TERMINAL=('paused_at_requested_boundary','cancelled','wall_capped','interrupted','stopped','failed','trained','completed')
CHECKPOINTS={}


def roots(config):
    legacy=(config['data_root']/'training-runs').resolve()
    configured=Path(config.get('training_runs_root',legacy)).expanduser()
    if not configured.is_absolute():raise ValueError('training_runs_root must be an explicit absolute path')
    return list(dict.fromkeys((configured.resolve(),legacy)))


def output_root(config):
    root=roots(config)[0]
    if config.get('training_runs_root') and not root.is_dir():
        raise OSError('The configured training run store is absent; restore its verified volume before creating jobs')
    location=config.get('physical_archive_volume')
    volume=Path(location).resolve() if location else None
    if volume and root.is_relative_to(volume) and not volume.is_mount():
        raise OSError('The configured training volume is not mounted')
    return root


def directory(config,identifier):
    if not re.fullmatch(PATTERN,identifier):raise ValueError('Unknown owned research job identifier')
    matches=[]
    for root in roots(config):
        candidate=root/identifier;output=candidate.resolve()
        if candidate.is_symlink() or output.parent!=root:raise ValueError('The requested research run leaves its owned store')
        if output.is_dir():matches.append(output)
    if len(matches)!=1:raise ValueError('Ambiguous duplicate owned run identity' if matches else 'The requested research run does not belong to this project')
    return matches[0]


def checkpoint_identity(path):
    stamp=path.stat();signature=(stamp.st_ino,stamp.st_mtime_ns,stamp.st_size)
    cached=CHECKPOINTS.get(str(path))
    if cached and cached[0]==signature:return cached[1]
    with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    after=path.stat()
    if signature!=(after.st_ino,after.st_mtime_ns,after.st_size):raise ValueError('The checkpoint changed during review')
    CHECKPOINTS[str(path)]=(signature,digest)
    return digest


def resume_details(output,run,progress,current):
    identity=run.get('identity',{})
    model=run.get('model')
    recipe=('visual-evidence-adaptation-v1' if output.name.startswith('visual-evidence-') else
            'native-act-fit-v1' if model=='act' else 'native-smolvla-fit-v1' if model=='smolvla' else None)
    corpus=run.get('corpus_sha256') or identity.get('source_corpus_sha256')
    technical=run.get('technical_only',run.get('technical',identity.get('technical_only')))
    checkpoint=output/'resume.pt'
    safe=checkpoint.is_file() and not checkpoint.is_symlink() and checkpoint.resolve().parent==output
    remaining=budget_remaining(run,progress,recipe)
    resumable=bool(current in TERMINAL and safe and recipe and corpus and technical is False and remaining)
    reason=('Run is active or its completion is unknown' if current not in TERMINAL else
            'Historical run has no owned optimizer checkpoint' if not safe else
            'Technical smoke runs remain separate from admitted physical fitting' if technical is not False else
            'Declared update or wall budget is complete' if not remaining else
            'Run recipe or corpus identity is unavailable' if not recipe or not corpus else None)
    return {'recipe_id':recipe,'corpus_sha256':corpus,'technical_only':technical,'resumable':resumable,
            'resume_reason':reason,'checkpoint_sha256':checkpoint_identity(checkpoint) if resumable else None}


def budget_remaining(run,progress,recipe):
    if recipe=='visual-evidence-adaptation-v1':
        identity=run.get('identity',{})
        total=identity.get('updates_per_model',0)
        models=progress.get('models') or {row['model']:row for row in run.get('models',[])}
        return bool(total and any(row.get('opportunities',0)<total for row in models.values())
                    and run.get('elapsed_s',0)<identity.get('wall_seconds_total',0))
    return bool(run.get('updates') and progress.get('optimizer_updates',run.get('optimizer_updates',0))<run['updates']
                and progress.get('elapsed_s',run.get('elapsed_s',0))<7200)


def status(config,identifier):
    output=directory(config,identifier)
    names=('run.json','progress.json','events_only-progress.json','events_plus_reveal-progress.json')
    receipts={name:load(output/name) for name in names if (output/name).is_file()}
    run,progress=receipts.get('run.json',{}),receipts.get('progress.json',{})
    candidates=[name for name in ('run.json','progress.json') if name in receipts]
    latest=max(candidates,key=lambda name:((output/name).stat().st_mtime_ns,name=='progress.json')) if candidates else None
    current=receipts[latest].get('status','unknown') if latest else 'unknown'
    return {'run_id':identifier,'status':current,'updated_at':output.stat().st_mtime,
            'storage_root':str(output.parent),
            'receipts':{name:public_record(record) for name,record in receipts.items()},'progress':public_record(progress or run),
            **resume_details(output,run,progress,current),
            'cancellation_requested':(output/'cancel.request').exists() and current not in TERMINAL,
            'cancellation_marker_retained':(output/'cancel.request').exists(),
            'reservation_authority':'existing Studio ResourceLease; this is not a compute ownership claim'}


def public_record(record):
    fields=('status','optimizer_updates','total_update_budget','total_wall_seconds','total_opportunities_per_model',
            'elapsed_s','coverage','model','technical','technical_only','updates','selected_update','opportunities')
    result={key:record[key] for key in fields if key in record}
    models=record.get('models')
    if isinstance(models,dict):result['models']={key:public_record(value) for key,value in models.items()}
    elif isinstance(models,list):result['models']={row['model']:public_record(row) for row in models}
    return result


def list_runs(config):
    found={}
    for root in roots(config):
        paths=[path for path in root.iterdir() if re.fullmatch(PATTERN,path.name) and path.is_dir() and not path.is_symlink()] if root.is_dir() else []
        for path in paths:found[path.name]=max(found.get(path.name,0),path.stat().st_mtime)
    identifiers=sorted(found,key=found.get,reverse=True)[:20]
    result=[]
    for identifier in identifiers:
        try:result.append(status(config,identifier))
        except (OSError,ValueError,KeyError,TypeError) as error:
            result.append({'run_id':identifier,'status':'unavailable','resumable':False,'resume_reason':str(error)})
    return {'runs':result,'scope':'owned project training runs; native leases remain authoritative'}


def require_resume(config,args):
    run=status(config,args['resume_run_id'])
    if not run['resumable'] or run['recipe_id']!=args['recipe_id'] or run['corpus_sha256']!=args['corpus_sha256']:
        raise ValueError(run.get('resume_reason') or 'Resume requires the same owned recipe and admitted corpus')
    if args.get('resume_checkpoint_sha256')!=run['checkpoint_sha256']:
        raise ValueError('The owned checkpoint changed after review; review this resume again')
    return run


def cancel(config,identifier):
    output=directory(config,identifier)
    atomic(output/'cancel.request',{'run_id':identifier,'reason':'Explicit cancellation of this owned research job'})
    return {'status':'cancellation_requested','run_id':identifier,
            'meaning':'The worker stops after its current bounded step and saves resumable optimizer and exposure state'}
