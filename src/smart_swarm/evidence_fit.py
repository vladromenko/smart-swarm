"""Bounded opportunities preserve optimizer, exposure and RNG state between explicit resumes."""
import random
import time
from pathlib import Path
import torch
from .episode import atomic,sha
from .evidence_resume import persist,save_torch
from .evidence_adaptation_score import calibrate,forecast,metrics
from .temporal_evidence import EvidenceHead,loss_for


def stopped(job):
    charge(job)
    return job.cancelled or (job.output/'cancel.request').exists() or job.elapsed>=job.identity['wall_seconds_total']


def charge(job):
    job.elapsed=job.elapsed_before+time.monotonic()-job.started_monotonic


def step(ctx,train,features,priors):
    index,=ctx.order.batch(ctx.step,1)
    row=train[index];feature=features[row['story_id']]
    ctx.model.train()
    loss=loss_for(ctx.model(feature['arm'],feature['tank']),row['labels'],priors,
                  reveal_weight=ctx.weight if row['labels']['terminal'] is not None else 0.)
    if not torch.isfinite(loss):raise ValueError('Nonfinite evidence loss')
    if loss.requires_grad:
        ctx.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctx.model.parameters(),5.)
        ctx.optimizer.step();ctx.scheduler.step()
    ctx.trace.append({'story_id':row['story_id'],'loss':float(loss.detach()),'optimizer_update':loss.requires_grad})
    ctx.indices.append(index);ctx.step+=1


def select(ctx,validation,features,priors,output):
    with torch.random.fork_rng(devices=[]):
        choice,candidates=calibrate(ctx.model,validation,features,priors)
    if ctx.best is None or choice['group_nll']<ctx.best:
        save_torch(output/(ctx.name+'.pt'),{'weights':ctx.model.state_dict(),'priors':priors,
            'temperature':choice['temperature'],'threshold':choice['threshold'],'selected_opportunity':ctx.step})
        atomic(output/(ctx.name+'-selection.json'),{'criterion':'full-validation group terminal NLL, decision cost tie-break',
            'choice':choice,'candidates':candidates})
        ctx.best,ctx.best_step=choice['group_nll'],ctx.step


def advance(job,ctx,rows,features,priors,stop_after=None):
    train=[row for row in rows if row['split']=='train']
    validation=[row for row in rows if row['split']=='validation']
    torch.set_rng_state(ctx.torch_rng);random.setstate(ctx.python_rng)
    target=min(job.identity['updates_per_model'],ctx.step+(stop_after or job.identity['updates_per_model']))
    while ctx.step<target and not stopped(job):
        step(ctx,train,features,priors)
        if ctx.step%max(1,job.identity['updates_per_model']//3)==0 or ctx.step==target:
            select(ctx,validation,features,priors,job.output)
        ctx.torch_rng,ctx.python_rng=torch.get_rng_state(),random.getstate()
        charge(job)
        persist(job)
    charge(job)
    return ctx.step==job.identity['updates_per_model']


def result(job,ctx,rows,features,priors):
    predictions=[];checkpoint=None
    if ctx.best is not None:
        path=job.output/(ctx.name+'.pt')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        with torch.random.fork_rng(devices=[]):
            model=EvidenceHead();model.load_state_dict(saved['weights'])
            predictions=forecast(model,[row for row in rows if row['split']=='validation'],features,priors,
                                 saved['temperature'],saved['threshold'])
        checkpoint=str(path)
    return {'model':ctx.name,'supervision_weight':ctx.weight,'opportunities':ctx.step,
        'optimizer_updates':sum(row['optimizer_update'] for row in ctx.trace),'checkpoint':checkpoint,
        'checkpoint_sha256':sha(Path(checkpoint)) if checkpoint else None,'selected_opportunity':ctx.best_step,
        'trace':ctx.trace,'coverage':ctx.order.coverage(ctx.indices),'validation':metrics(predictions) if predictions else None,
        'predictions':predictions,'resume_state':str(job.output/'resume.pt')}
