"""Bounded native optimizer state and recovery inside the existing reservation worker."""
import os
from pathlib import Path
import random
import signal
import time
from types import SimpleNamespace
import torch
from torch.utils.data import default_collate
from .episode import atomic, load, sha
from .training_sampling import CorpusOrder
from .native_validation import evaluate


def initialize(corpus, output, options):
    from .physical_training import NativeTrainingData, training_statistics, policy_for
    from .lab_jobs import motor_eligibility
    from .physical_motor_dataset import CAMERA_KEYS
    torch.set_num_threads(2)
    torch.manual_seed(3)
    random.seed(3)
    record = load(corpus)
    technical, model = options['technical'], options['model']
    split = 'development' if technical else 'train'
    if not technical and not motor_eligibility(record)['eligible']:
        raise ValueError('INSUFFICIENT_DATA. Independent train and validation groups are required')
    profile = act_profile(options)
    chunk = profile['chunk_size'] if profile else 3 if technical else 50 if model=='smolvla' else 24
    reader = NativeTrainingData(record,split,chunk,technical=technical,profile=profile)
    validation = reader if technical else NativeTrainingData(record,'validation',chunk,profile=profile)
    if not len(reader) or not len(validation):
        raise ValueError('INSUFFICIENT_DATA. Empty training or validation cohort')
    identity = {key:options[key] for key in ('model','technical','updates','weights','backbone','batch_size')}
    identity.update(corpus_sha256=sha(corpus),ordered_cameras=profile['cameras'] if profile else list(CAMERA_KEYS),
                    device='cpu',precision='float32',
                    initialization=initialization(options),seed=3,
                    selection='minimum full-validation mean group native action MAE, first checkpoint wins ties')
    if profile:
        identity['native_profile'] = profile
    identity = {key:str(value) if isinstance(value,Path) else value for key,value in identity.items()}
    output.mkdir(parents=True,exist_ok=options['resume'])
    policy, pre, post = policy_for(model,{} if profile else training_statistics(reader),technical=technical,
                                   weights=options['weights'],backbone=options['backbone'])
    optimizer = torch.optim.AdamW(policy.parameters(),lr=1e-5)
    ctx = SimpleNamespace(output=output,identity=identity,policy=policy,pre=pre,post=post,optimizer=optimizer,
         scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.), reader=reader,validation=validation,
         step=0,indices=[],losses=[],elapsed=0.,best=None,best_step=None,status='running')
    ctx.sampler = CorpusOrder([reader.identity(i) for i in range(len(reader))])
    if options['resume']:
        restore(ctx)
        clear_cancel(ctx,options)
    return ctx


def restore(ctx):
    saved = torch.load(ctx.output/'resume.pt',map_location='cpu',weights_only=False)
    if saved['identity']!=ctx.identity:
        raise ValueError('Resume requires identical corpus, initialization, model and total update budget')
    ctx.policy.load_state_dict(saved['policy'])
    ctx.optimizer.load_state_dict(saved['optimizer'])
    ctx.scheduler.load_state_dict(saved['scheduler'])
    torch.set_rng_state(saved['torch_rng'])
    random.setstate(saved['python_rng'])
    for key in ('step','indices','losses','elapsed','best','best_step'):
        setattr(ctx,key,saved[key])


def persist(ctx):
    saved = {key:getattr(ctx,key) for key in ('identity','step','indices','losses','elapsed','best','best_step')}
    saved.update(policy=ctx.policy.state_dict(),optimizer=ctx.optimizer.state_dict(),scheduler=ctx.scheduler.state_dict(),
                 torch_rng=torch.get_rng_state(),python_rng=random.getstate())
    temporary = ctx.output/'resume.tmp'
    torch.save(saved,temporary)
    os.replace(temporary,ctx.output/'resume.pt')
    atomic(ctx.output/'progress.json',{'status':ctx.status,'optimizer_updates':ctx.step,
        'total_update_budget':ctx.identity['updates'],'elapsed_s':ctx.elapsed,'coverage':ctx.sampler.coverage(ctx.indices)})


def checkpoint(ctx, name):
    directory = ctx.output/name
    ctx.policy.save_pretrained(directory)
    ctx.pre.save_pretrained(directory)
    ctx.post.save_pretrained(directory)
    return directory


def train_step(ctx):
    indices = ctx.sampler.batch(len(ctx.indices),ctx.identity['batch_size'])
    ctx.policy.train()
    ctx.optimizer.zero_grad(set_to_none=True)
    loss, _ = ctx.policy(ctx.pre(default_collate([ctx.reader[i] for i in indices])))
    if not torch.isfinite(loss):
        raise ValueError('Native optimizer produced a nonfinite loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ctx.policy.parameters(),1.)
    ctx.optimizer.step()
    ctx.scheduler.step()
    ctx.step += 1
    ctx.indices.extend(indices)
    ctx.losses.append(float(loss.detach()))


def run(ctx, options):
    started, previous = time.monotonic(),ctx.elapsed
    stop = options['stop_after'] or ctx.identity['updates']
    target = min(ctx.identity['updates'],ctx.step+stop)
    cancelled = []
    old = signal.signal(signal.SIGTERM,lambda *_:cancelled.append(True))
    try:
        while ctx.step<target and not cancelled and not (ctx.output/'cancel.request').exists() and ctx.elapsed<options['wall_seconds']:
            train_step(ctx)
            ctx.elapsed = previous + time.monotonic()-started
            if ctx.step%options['validation_every']==0 or ctx.step==target:
                proof = evaluate(ctx.policy,ctx.pre,ctx.post,ctx.validation)
                atomic(ctx.output/'validation-latest.json',proof)
                if ctx.best is None or proof['selection_metric']<ctx.best:
                    ctx.best,ctx.best_step = proof['selection_metric'],ctx.step
                    checkpoint(ctx,'best_model')
                    atomic(ctx.output/'validation-best.json',proof)
            ctx.elapsed = previous + time.monotonic()-started
            persist(ctx)
        ctx.status = ('cancelled' if cancelled or (ctx.output/'cancel.request').exists() else
                      'wall_capped' if ctx.elapsed>=options['wall_seconds'] else
                      'trained' if ctx.step==ctx.identity['updates'] else 'paused_at_requested_boundary')
        checkpoint(ctx,'pretrained_model')
        persist(ctx)
    finally:
        signal.signal(signal.SIGTERM,old)
    return report(ctx)


def report(ctx):
    from importlib.metadata import version
    from .physical_training import reload_evaluate
    proof = reload_evaluate(ctx.output/'best_model',ctx.validation) if ctx.best is not None else None
    record = {**ctx.identity,'status':ctx.status,'optimizer_updates':ctx.step,'losses':ctx.losses,
        'sample_ids':[ctx.reader.identity(i) for i in ctx.indices],'coverage':ctx.sampler.coverage(ctx.indices),
        'checkpoint':str(ctx.output/'best_model'),'last_checkpoint':str(ctx.output/'pretrained_model'),
        'resume_state':str(ctx.output/'resume.pt'),'selected_update':ctx.best_step,'evaluation':proof,
        'normalization_source':(ctx.identity.get('native_profile') or {}).get('normalization_source','training prefix rows only'),'elapsed_s':ctx.elapsed,'closed_loop_manipulations':0,
        'technical_validation_overlap':ctx.identity['technical'],'lerobot_version':version('lerobot'),
        'source':'synthetic_test' if ctx.identity['technical'] else 'hardware',
        'run_mode':'native_replay_fixture' if ctx.identity['technical'] else 'hardware_recordings',
        'image_profile':(ctx.identity.get('native_profile') or {}).get('kind','native-two-rgb-128-v1'),'execution_qualification':'not_granted',
        'resource_receipt':os.environ.get('SMART_SWARM_RESOURCE_RECEIPT'),'final_test_accessed':False}
    atomic(ctx.output/'run.json',record)
    return record


def initialization(options):
    from importlib.metadata import version
    installed = version('lerobot')
    if installed!='0.6.1':
        raise ValueError('This bridge is pinned to installed LeRobot 0.6.1; verify adapters before changing versions')
    files = {}
    for key in ('weights','backbone'):
        directory = options[key]
        if directory is not None:
            directory = Path(directory)
            paths = [*directory.glob('*.safetensors'),*directory.glob('*.json')]
            files[key] = {p.name:sha(p) for p in sorted(paths)}
    return {'lerobot_version':installed,'kind':'verified_local_pretrained' if options['weights'] else 'seeded_random',
            'files':files,'training_seed':3}


def clear_cancel(ctx, options):
    path = ctx.output/'cancel.request'
    if path.exists() and path.read_bytes()==options.get('cancel_at_start'):
        path.unlink()


def act_profile(options):
    if options['model']=='act' and not options['technical']:
        if options['weights'] is None:
            raise ValueError('Native ACT adaptation requires a reviewed existing Studio checkpoint')
        from .native_act_profile import inspect
        return inspect(options['weights'])
    return None
