"""Executable bounded event-only and event-plus-reveal adaptation jobs."""
from collections import Counter
import os
import time
import torch
from .episode import atomic
from .evidence_adaptation_data import prepared
from .memory import CUBE_SUPPORT, PERMUTATIONS


def priors_for(rows):
    groups = Counter(row['scene_group_id'] for row in rows)
    result = []
    for name,vocabulary in (('settled_placement',CUBE_SUPPORT),('relocation_assignment',PERMUTATIONS)):
        counts = dict.fromkeys(vocabulary,.5)
        for row in rows:
            label = row['labels'][name]
            if label is not None:
                counts[label] += 1/groups[row['scene_group_id']]
        result.append([counts[label]/sum(counts.values()) for label in vocabulary])
    return result


def run(data, output, *, updates=120, wall_seconds=1800, resume=False, stop_after=None, elapsed_initial=0.):
    from .evidence_resume import initialize,persist,VARIANTS
    from .evidence_fit import advance,stopped,result,charge
    import signal
    if not 1<=updates<=120 or not 1<=wall_seconds<=1800 or stop_after is not None and stop_after<1:
        raise ValueError('Evidence pilot exceeds the original small-model caps or has an invalid stop boundary')
    torch.set_num_threads(2)
    started=time.monotonic()
    preparation,rows,features=prepared(data)
    job=initialize(data,output,preparation,rows,updates,wall_seconds,resume,elapsed_initial)
    priors=priors_for([row for row in rows if row['split']=='train'])
    job.elapsed+=time.monotonic()-started
    job.elapsed_before,job.started_monotonic=job.elapsed,time.monotonic()
    old=signal.signal(signal.SIGTERM,lambda *_:setattr(job,'cancelled',True))
    paused=False
    try:
        job.status='running'
        for name,weight in VARIANTS:
            ctx=job.models[name]
            if not paused and not stopped(job) and ctx.step<updates:
                paused=not advance(job,ctx,rows,features,priors,stop_after)
        job.status=('cancelled' if job.cancelled or (output/'cancel.request').exists() else
                    'wall_capped' if job.elapsed>=wall_seconds else
                    'completed' if all(ctx.step==updates for ctx in job.models.values()) else 'paused_at_requested_boundary')
        models=[result(job,job.models[name],rows,features,priors) for name,weight in VARIANTS]
        charge(job)
        persist(job)
        record={'status':job.status,'technical_only':preparation['technical_only'],'preparation':preparation,
            'models':models,'elapsed_s':job.elapsed,'physical_results':0,'final_test_inputs_opened':0,
            'resource_receipt':os.environ.get('SMART_SWARM_RESOURCE_RECEIPT'),'resume_state':str(output/'resume.pt'),
            'identity':job.identity,'runtime_input_namespace':'role-scoped visual features only; labels and operator context excluded'}
        atomic(output/'run.json',record)
        return record
    finally:
        signal.signal(signal.SIGTERM,old)
