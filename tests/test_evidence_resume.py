"""Recovery uses deterministic state fixtures; no model forward or optimizer step is launched."""
from pathlib import Path
import random
import torch
import pytest
from smart_swarm.episode import atomic,load,sha
from smart_swarm.evidence_adaptation import run
from smart_swarm import evidence_fit,evidence_resume


def prepared_fixture(root):
    data=root/'prepared';data.mkdir()
    records=[{'story_id':name,'scene_group_id':group,'split':split,
        'labels':{'settled_placement':'cyan','relocation_assignment':'cyan_left','terminal':'left'}}
        for name,group,split in (('train-a','train-1','train'),('train-b','train-2','train'),('validation','val-1','validation'))]
    features={row['story_id']:{'arm':None,'tank':None} for row in records}
    torch.save(features,data/'features.pt');atomic(data/'supervision.json',{'records':records})
    atomic(data/'preparation.json',{'technical_only':True,'source_corpus_sha256':'a'*64,'encoder_sha256':'b'*64,
        'features_sha256':sha(data/'features.pt'),'supervision_sha256':sha(data/'supervision.json'),'final_test_inputs_opened':0})
    return data


@pytest.fixture
def simulated_steps(monkeypatch):
    def step(ctx,train,features,priors):
        index,=ctx.order.batch(ctx.step,1)
        value=torch.rand(()).item()+random.random()
        parameter=next(ctx.model.parameters())
        with torch.no_grad():parameter.add_(value)
        previous=ctx.optimizer.state.get(parameter,{}).get('step',torch.tensor(0.))
        ctx.optimizer.state[parameter]={'step':previous+1,'exp_avg':torch.full_like(parameter,value),
                                        'exp_avg_sq':torch.full_like(parameter,value*value)}
        ctx.scheduler.last_epoch+=1
        ctx.indices.append(index);ctx.step+=1
        ctx.trace.append({'story_id':train[index]['story_id'],'loss':value,'optimizer_update':False})
    def calibrate(model,rows,features,priors):
        value=-float(next(model.parameters()).flatten()[0].detach())
        return {'group_nll':value,'temperature':1.,'threshold':.75},[]
    monkeypatch.setattr(evidence_fit,'step',step)
    monkeypatch.setattr(evidence_fit,'calibrate',calibrate)
    monkeypatch.setattr(evidence_fit,'forecast',lambda *args:[])
    return step


def test_existing_recipe_resumes_only_the_owned_evidence_run(tmp_path,monkeypatch):
    import subprocess
    from smart_swarm import lab_jobs,physical_evidence_dataset
    config={'data_root':tmp_path,'training_runtime':'/usr/bin/python3','evidence_encoder':str(tmp_path/'encoder.pth')}
    Path(config['evidence_encoder']).write_bytes(b'technical encoder identity only')
    corpus={'records':[{'story_id':name,'scene_group_id':name,'split':split,'labels':{}}
        for name,split in (('train','train'),('validation','validation'))]}
    manifest=tmp_path/'corpus.json';atomic(manifest,corpus);corpus['manifest']=str(manifest)
    output=tmp_path/'training-runs/visual-evidence-012345abcdef';output.mkdir(parents=True)
    calls=[]
    def command(args,**kwargs):
        calls.append(args);atomic(output/'run.json',{'status':'completed'})
    monkeypatch.setattr(physical_evidence_dataset,'publish',lambda _:corpus)
    monkeypatch.setattr(subprocess,'run',command)
    result=lab_jobs.submit_evidence(config,{'recipe_id':'visual-evidence-adaptation-v1',
        'resume_run_id':output.name,'corpus_sha256':sha(manifest)})
    assert result['status']=='completed' and calls[0][-1]=='--resume'
    assert calls[0][calls[0].index('--output')+1]==str(output)


def test_cli_reuses_only_matching_prepared_inputs_and_never_regenerates_resume(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts.train_visual_evidence import prepare_inputs
    from smart_swarm import evidence_adaptation_data
    data=prepared_fixture(tmp_path);corpus=tmp_path/'corpus.json';encoder=tmp_path/'encoder.pth'
    corpus.write_bytes(b'labelled technical corpus');encoder.write_bytes(b'cached encoder fixture')
    report=load(data/'preparation.json')
    atomic(data/'preparation.json',{**report,'source_corpus_sha256':sha(corpus),'encoder_sha256':sha(encoder)})
    def forbidden(*args,**kwargs):raise AssertionError('Existing prepared inputs must not be regenerated')
    monkeypatch.setattr(evidence_adaptation_data,'prepare',forbidden)
    args=SimpleNamespace(data=data,corpus=corpus,weights=encoder,technical=True,resume=True)
    assert prepare_inputs(args)['technical_only']
    corpus.write_bytes(b'changed corpus')
    with pytest.raises(ValueError,match='differs'):prepare_inputs(args)
    args.data=tmp_path/'absent'
    with pytest.raises(ValueError,match='original hashed'):prepare_inputs(args)


def test_pause_resume_matches_uninterrupted_rng_optimizer_scheduler_and_exposure(tmp_path,simulated_steps):
    data=prepared_fixture(tmp_path)
    full=run(data,tmp_path/'full',updates=4,wall_seconds=60)
    partial=run(data,tmp_path/'resumed',updates=4,wall_seconds=60,stop_after=2)
    assert partial['status']=='paused_at_requested_boundary'
    assert [row['opportunities'] for row in partial['models']]==[2,0]
    resumed=run(data,tmp_path/'resumed',updates=4,wall_seconds=60,resume=True)
    assert resumed['status']=='completed' and resumed['elapsed_s']>=partial['elapsed_s']
    assert resumed['final_test_inputs_opened']==0 and resumed['technical_only']
    expected=torch.load(tmp_path/'full/resume.pt',weights_only=False)
    actual=torch.load(tmp_path/'resumed/resume.pt',weights_only=False)
    for name in expected['models']:
        left,right=expected['models'][name],actual['models'][name]
        assert left['trace']==right['trace'] and left['indices']==right['indices']
        assert left['scheduler']==right['scheduler'] and torch.equal(left['torch_rng'],right['torch_rng'])
        assert left['python_rng']==right['python_rng']
        assert all(torch.equal(value,right['model'][key]) for key,value in left['model'].items())
        assert all(torch.equal(value,right['optimizer']['state'][index][key])
                   for index,state in left['optimizer']['state'].items() for key,value in state.items())
        assert full['models'][0]['coverage']['unique_samples']==2


def test_resume_rejects_changed_total_budget_or_encoder_without_overwriting_weights(tmp_path,simulated_steps):
    data=prepared_fixture(tmp_path);output=tmp_path/'run'
    run(data,output,updates=4,wall_seconds=60,stop_after=1)
    original=(output/'events_only.pt').read_bytes()
    for options in ({'updates':5,'wall_seconds':60},{'updates':4,'wall_seconds':61}):
        with pytest.raises(ValueError,match='identical corpus'):
            run(data,output,resume=True,**options)
    report=load(data/'preparation.json');atomic(data/'preparation.json',{**report,'encoder_sha256':'c'*64})
    with pytest.raises(ValueError,match='identical corpus'):
        run(data,output,updates=4,wall_seconds=60,resume=True)
    assert (output/'events_only.pt').read_bytes()==original


def test_resume_acknowledges_old_cancel_and_preserves_new_cancel_after_one_bounded_step(tmp_path,simulated_steps,monkeypatch):
    data=prepared_fixture(tmp_path);output=tmp_path/'run'
    run(data,output,updates=4,wall_seconds=60,stop_after=1)
    atomic(output/'cancel.request',{'scope':'old explicit cancellation'})
    def cancel_during_step(ctx,*args):
        simulated_steps(ctx,*args)
        atomic(output/'cancel.request',{'scope':'new cancellation while resumed'})
    monkeypatch.setattr(evidence_fit,'step',cancel_during_step)
    cancelled=run(data,output,updates=4,wall_seconds=60,resume=True)
    assert cancelled['status']=='cancelled' and cancelled['models'][0]['opportunities']==2
    assert load(output/'cancel.request')['scope']=='new cancellation while resumed'
    assert (output/'resume.pt').is_file() and cancelled['models'][1]['opportunities']==0


def test_consumed_wall_budget_never_resets_on_resume(tmp_path,simulated_steps,monkeypatch):
    data=prepared_fixture(tmp_path);output=tmp_path/'run'
    run(data,output,updates=4,wall_seconds=60,stop_after=1)
    state=torch.load(output/'resume.pt',weights_only=False);state['elapsed']=60.
    evidence_resume.save_torch(output/'resume.pt',state)
    def forbidden(*args):raise AssertionError('A consumed total wall budget must not admit another opportunity')
    monkeypatch.setattr(evidence_fit,'step',forbidden)
    result=run(data,output,updates=4,wall_seconds=60,resume=True)
    assert result['status']=='wall_capped' and result['models'][0]['opportunities']==1
    assert result['elapsed_s']>=60


def test_interrupted_selected_checkpoint_is_retained_and_committed_selection_recovers(tmp_path,simulated_steps):
    data=prepared_fixture(tmp_path);output=tmp_path/'run'
    run(data,output,updates=4,wall_seconds=60,stop_after=1)
    path=output/'events_only.pt';ahead=torch.load(path,weights_only=True);ahead['selected_opportunity']=999
    evidence_resume.save_torch(path,ahead);interrupted=sha(path)
    run(data,output,updates=4,wall_seconds=60,resume=True,stop_after=1)
    archived=output/'interrupted-checkpoints'/('events_only-'+interrupted+'.pt')
    assert archived.is_file() and sha(archived)==interrupted
    assert torch.load(path,weights_only=True)['selected_opportunity']!=999
