"""Owned run metadata, cancellation and reviewed resume never start a worker."""
from pathlib import Path
import os
import pytest
from smart_swarm import lab_job_control as jobs
from smart_swarm.episode import atomic,load,sha


def native_run(root,identifier,**changes):
    output=root/identifier;output.mkdir(parents=True)
    record={'status':'paused_at_requested_boundary','model':'act','technical':False,
            'corpus_sha256':'a'*64,'updates':5000,'optimizer_updates':5,'elapsed_s':10}
    record.update(changes);atomic(output/'run.json',record)
    (output/'resume.pt').write_bytes(b'owned checkpoint metadata fixture; not loaded as torch')
    return output


def test_configured_store_and_legacy_runs_are_listed_and_resolved_without_moving_data(tmp_path):
    legacy=tmp_path/'data/training-runs';configured=tmp_path/'verified-volume/runs'
    first=native_run(legacy,'native-motor-0123456789ab')
    second=native_run(configured,'native-motor-abcdef012345')
    config={'data_root':tmp_path/'data','training_runs_root':str(configured)}
    listed=jobs.list_runs(config)['runs']
    assert {row['run_id'] for row in listed}=={first.name,second.name}
    assert all(row['resumable'] for row in listed)
    assert jobs.directory(config,first.name)==first and jobs.directory(config,second.name)==second
    assert jobs.output_root(config)==configured and all((path/'resume.pt').is_file() for path in (first,second))


def test_duplicate_identity_and_foreign_symlink_are_rejected_without_cancelling_either(tmp_path):
    legacy=tmp_path/'data/training-runs';configured=tmp_path/'volume/runs';identifier='native-motor-0123456789ab'
    first=native_run(legacy,identifier);second=native_run(configured,identifier)
    config={'data_root':tmp_path/'data','training_runs_root':str(configured)}
    with pytest.raises(ValueError,match='Ambiguous'):jobs.cancel(config,identifier)
    listed=jobs.list_runs(config)['runs'];assert len(listed)==1 and listed[0]['status']=='unavailable'
    assert not (first/'cancel.request').exists() and not (second/'cancel.request').exists()
    foreign=tmp_path/'foreign';foreign.mkdir();link=configured/'native-motor-111111111111';link.symlink_to(foreign)
    with pytest.raises(ValueError,match='leaves its owned store'):jobs.directory(config,link.name)


def test_resume_matches_recipe_corpus_terminal_state_and_checkpoint_identity(tmp_path):
    config={'data_root':tmp_path};output=native_run(tmp_path/'training-runs','native-motor-0123456789ab')
    run=jobs.status(config,output.name)
    args={'resume_run_id':output.name,'recipe_id':'native-act-fit-v1','corpus_sha256':'a'*64,
          'resume_checkpoint_sha256':run['checkpoint_sha256']}
    assert jobs.require_resume(config,args)['resumable']
    (output/'resume.pt').write_bytes(b'changed owned checkpoint')
    with pytest.raises(ValueError,match='changed after review'):jobs.require_resume(config,args)
    atomic(output/'progress.json',{'status':'running','optimizer_updates':6})
    assert not jobs.status(config,output.name)['resumable']
    assert jobs.cancel(config,output.name)['status']=='cancellation_requested'
    assert (output/'cancel.request').is_file()


def test_completed_or_technical_runs_are_retained_without_becoming_resume_candidates(tmp_path):
    config={'data_root':tmp_path}
    completed=native_run(tmp_path/'training-runs','native-motor-0123456789ab',status='trained',optimizer_updates=5000)
    technical=native_run(tmp_path/'training-runs','native-motor-abcdef012345',technical=True)
    assert not jobs.status(config,completed.name)['resumable']
    assert jobs.status(config,technical.name)['technical_only']
    assert not jobs.status(config,technical.name)['resumable']
    assert len(jobs.list_runs(config)['runs'])==2


def test_missing_or_unmounted_configured_store_is_never_recreated(tmp_path):
    absent=tmp_path/'absent/runs'
    with pytest.raises(OSError,match='store is absent'):
        jobs.output_root({'data_root':tmp_path,'training_runs_root':str(absent)})
    assert not absent.exists()
    absent.mkdir(parents=True)
    with pytest.raises(OSError,match='not mounted'):
        jobs.output_root({'data_root':tmp_path,'training_runs_root':str(absent),'physical_archive_volume':str(absent.parent)})


def test_new_evidence_job_uses_configured_store_and_legacy_resume_keeps_its_original_store(tmp_path,monkeypatch):
    import subprocess
    from smart_swarm import lab_jobs,physical_evidence_dataset
    configured=tmp_path/'volume/runs';configured.mkdir(parents=True)
    encoder=tmp_path/'encoder.pth';encoder.write_bytes(b'cached encoder fixture')
    config={'data_root':tmp_path/'data','training_runs_root':str(configured),'training_runtime':'/usr/bin/python3','evidence_encoder':str(encoder)}
    manifest=tmp_path/'corpus.json';corpus={'records':[{'story_id':name,'scene_group_id':name,'split':split} for name,split in (('train','train'),('validation','validation'))]}
    atomic(manifest,corpus);corpus['manifest']=str(manifest);calls=[]
    monkeypatch.setattr(physical_evidence_dataset,'publish',lambda _:corpus)
    def execute(command,**kwargs):
        output=Path(command[command.index('--output')+1]);output.mkdir(parents=True,exist_ok=True)
        atomic(output/'run.json',{'status':'completed'});calls.append(output)
    monkeypatch.setattr(subprocess,'run',execute)
    args={'recipe_id':'visual-evidence-adaptation-v1','corpus_sha256':sha(manifest)}
    lab_jobs.submit_evidence(config,args);assert calls[-1].parent==configured
    legacy=config['data_root']/'training-runs/visual-evidence-0123456789ab';legacy.mkdir(parents=True)
    lab_jobs.submit_evidence(config,{**args,'resume_run_id':legacy.name})
    assert calls[-1]==legacy
