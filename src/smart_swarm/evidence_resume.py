"""Atomic evidence optimizer recovery tied to the same inputs, code and total budgets."""
from pathlib import Path
from types import SimpleNamespace
import os
import random
import torch
from .episode import atomic,sha
from .training_sampling import CorpusOrder

VARIANTS = (('events_only',0.),('events_plus_reveal',.35))
STATE_KEYS = ('step','indices','trace','best','best_step','torch_rng','python_rng')


def identity(data,preparation,updates,wall_seconds):
    root=Path(__file__).parent
    sources=('evidence_adaptation.py','evidence_resume.py','evidence_fit.py','temporal_evidence.py',
             'evidence_adaptation_score.py','evidence_adaptation_data.py','training_sampling.py')
    return {'schema':'smart-swarm-evidence-resume-v1','updates_per_model':updates,'wall_seconds_total':wall_seconds,
        'preparation_sha256':sha(data/'preparation.json'),'source_corpus_sha256':preparation['source_corpus_sha256'],
        'encoder_sha256':preparation['encoder_sha256'],'features_sha256':preparation['features_sha256'],
        'supervision_sha256':preparation['supervision_sha256'],'technical_only':preparation['technical_only'],
        'source_sha256':{name:sha(root/name) for name in sources},'torch_version':str(torch.__version__),
        'device':'cpu','precision':'float32','torch_threads':2,'seed':3,'batch_size':1,
        'optimizer':'AdamW','learning_rate':.001,'scheduler':'constant','variants':dict(VARIANTS),
        'selection':'minimum full-validation group terminal NLL; first checkpoint wins ties'}


def variant(name,weight,rows):
    from .temporal_evidence import EvidenceHead
    torch.manual_seed(3);random.seed(3)
    model=EvidenceHead()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    order=CorpusOrder([{'scene_group_id':r['scene_group_id'],'episode_prefix':r['story_id']} for r in rows])
    return SimpleNamespace(name=name,weight=weight,model=model,optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.),order=order,
        step=0,indices=[],trace=[],best=None,best_step=None,torch_rng=torch.get_rng_state(),python_rng=random.getstate())


def initialize(data,output,preparation,rows,updates,wall_seconds,resume,elapsed=0.):
    expected=identity(data,preparation,updates,wall_seconds)
    marker=cancel_snapshot(output)
    if resume and not (output/'resume.pt').is_file():
        raise ValueError('This run has no evidence optimizer resume state. Existing selected weights remain retained; use a new run.')
    output.mkdir(parents=True,exist_ok=resume)
    train=[row for row in rows if row['split']=='train']
    job=SimpleNamespace(output=output,identity=expected,elapsed=elapsed,status='initialized',cancelled=False,
        models={name:variant(name,weight,train) for name,weight in VARIANTS})
    if resume:
        restore(job)
        job.elapsed+=elapsed
        if marker and cancel_snapshot(output)==marker:(output/'cancel.request').unlink()
    persist(job)
    return job


def cancel_snapshot(output):
    path=output/'cancel.request'
    if not path.is_file():return None
    status=path.stat()
    return status.st_ino,status.st_mtime_ns,status.st_size,sha(path)


def save_torch(path,value):
    pending=path.with_name(path.name+'.pending')
    torch.save(value,pending)
    os.replace(pending,path)


def persist(job):
    models={}
    for name,ctx in job.models.items():
        selected=job.output/(name+'.pt')
        models[name]={**{key:getattr(ctx,key) for key in STATE_KEYS},'model':ctx.model.state_dict(),
            'optimizer':ctx.optimizer.state_dict(),'scheduler':ctx.scheduler.state_dict(),
            'selected':torch.load(selected,weights_only=True) if ctx.best is not None else None,
            'selected_sha256':sha(selected) if ctx.best is not None else None}
        atomic(job.output/(name+'-progress.json'),{'opportunities':ctx.step,'coverage':ctx.order.coverage(ctx.indices)})
    save_torch(job.output/'resume.pt',{'identity':job.identity,'elapsed':job.elapsed,'models':models})
    atomic(job.output/'progress.json',{'status':job.status,'elapsed_s':job.elapsed,
        'total_wall_seconds':job.identity['wall_seconds_total'],'total_opportunities_per_model':job.identity['updates_per_model'],
        'models':{name:{'opportunities':ctx.step,'coverage':ctx.order.coverage(ctx.indices)} for name,ctx in job.models.items()}})


def restore(job):
    saved=torch.load(job.output/'resume.pt',map_location='cpu',weights_only=False)
    if saved['identity']!=job.identity:
        raise ValueError('Evidence resume requires identical corpus, encoder, features, labels, code, model and total budgets')
    job.elapsed=saved['elapsed']
    for name,ctx in job.models.items():
        record=saved['models'][name]
        for key in STATE_KEYS:setattr(ctx,key,record[key])
        ctx.model.load_state_dict(record['model'])
        ctx.optimizer.load_state_dict(record['optimizer'])
        ctx.scheduler.load_state_dict(record['scheduler'])
        recover_selected(job.output,name,record)


def recover_selected(output,name,record):
    path=output/(name+'.pt')
    if record.get('selected') is not None and (not path.is_file() or sha(path)!=record['selected_sha256']):
        if path.is_file():
            history=output/'interrupted-checkpoints';history.mkdir(exist_ok=True)
            retained=history/(name+'-'+sha(path)+'.pt')
            if not retained.exists():retained.hardlink_to(path)
        save_torch(path,record['selected'])
