"""Executable bounded event-only and event-plus-reveal adaptation jobs."""
from collections import Counter
from pathlib import Path
import os
import time
import torch
from .episode import atomic, sha
from .evidence_adaptation_data import prepared
from .evidence_adaptation_score import calibrate, forecast, metrics
from .memory import CUBE_SUPPORT, PERMUTATIONS
from .temporal_evidence import EvidenceHead, loss_for
from .training_sampling import CorpusOrder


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


def fit_variant(name, weight, rows, features, priors, output, updates, deadline):
    torch.manual_seed(3)
    model = EvidenceHead()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    train = [r for r in rows if r['split']=='train']
    validation = [r for r in rows if r['split']=='validation']
    order = CorpusOrder([{'scene_group_id':r['scene_group_id'],'episode_prefix':r['story_id']} for r in train])
    trace, indices, best = [],[],None
    for step in range(updates):
        if time.monotonic()<deadline and not (output/'cancel.request').exists():
            index, = order.batch(step,1)
            row = train[index]
            feature = features[row['story_id']]
            loss = loss_for(model(feature['arm'],feature['tank']),row['labels'],priors,
                            reveal_weight=weight if row['labels']['terminal'] is not None else 0.)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite evidence loss')
            if loss.requires_grad:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
            trace.append({'story_id':row['story_id'],'loss':float(loss.detach()),'optimizer_update':loss.requires_grad})
            indices.append(index)
            if (step+1)%max(1,updates//3)==0 or step+1==updates:
                best = select(model,validation,features,priors,output,name,step+1,best)
            atomic(output/f'{name}-progress.json',{'opportunities':len(trace),'coverage':order.coverage(indices)})
    if best is None:
        raise ValueError('No evidence validation checkpoint completed within the bound')
    saved = torch.load(output/f'{name}.pt',weights_only=True)
    model.load_state_dict(saved['weights'])
    predictions = forecast(model,validation,features,priors,saved['temperature'],saved['threshold'])
    return {'model':name,'supervision_weight':weight,'opportunities':len(trace),'optimizer_updates':sum(r['optimizer_update'] for r in trace),
        'checkpoint':str(output/f'{name}.pt'),'checkpoint_sha256':sha(output/f'{name}.pt'),'trace':trace,
        'coverage':order.coverage(indices),'validation':metrics(predictions),'predictions':predictions}


def select(model, rows, features, priors, output, name, update, best):
    choice,candidates = calibrate(model,rows,features,priors)
    if best is None or choice['group_nll']<best:
        torch.save({'weights':model.state_dict(),'priors':priors,'temperature':choice['temperature'],
                    'threshold':choice['threshold'],'selected_opportunity':update},output/f'{name}.pt')
        atomic(output/f'{name}-selection.json',{'criterion':'full-validation group terminal NLL, decision cost tie-break',
            'choice':choice,'candidates':candidates})
        return choice['group_nll']
    return best


def run(data, output, *, updates=120, wall_seconds=1800):
    if not 1<=updates<=120 or not 1<=wall_seconds<=1800:
        raise ValueError('Evidence pilot exceeds the original small-model caps')
    torch.set_num_threads(2)
    preparation,rows,features = prepared(data)
    output.mkdir(parents=True,exist_ok=False)
    priors = priors_for([r for r in rows if r['split']=='train'])
    started = time.monotonic()
    models = [fit_variant(name,weight,rows,features,priors,output,updates,started+wall_seconds)
              for name,weight in (('events_only',0.),('events_plus_reveal',.35))]
    state = 'cancelled' if (output/'cancel.request').exists() else 'wall_capped' if time.monotonic()-started>=wall_seconds else 'completed'
    result = {'status':state,'technical_only':preparation['technical_only'],'preparation':preparation,
        'models':models,'elapsed_s':time.monotonic()-started,'physical_results':0,'final_test_inputs_opened':0,
        'resource_receipt':os.environ.get('SMART_SWARM_RESOURCE_RECEIPT'),
        'runtime_input_namespace':'role-scoped visual features only; labels and operator context excluded'}
    atomic(output/'run.json',result)
    return result
