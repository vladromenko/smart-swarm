"""Read-only common gateway/peer rehearsal with isolated, explicitly technical journals."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib
import httpx
from fastapi import FastAPI
from smart_swarm.episode import atomic
from smart_swarm.lab_api import HomebrainProject


def registration(args, root):
    cfg = tomllib.loads(args.config.read_text())
    cfg['data_root'] = str(root/'project-data')
    config = root/'project.toml'
    config.write_text('\n'.join(f'{key} = {str(value).lower() if type(value) is bool else json.dumps(value)}'
                                for key,value in cfg.items())+'\n')
    environment = {'PYTHONPATH':str(Path(__file__).resolve().parents[1]/'src'),'SMART_SWARM_CONFIG':str(config)}
    source = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    atomic(root/'smart-swarm.json',{'working_directory':str(source),'repository_path':str(source),'source_commit':commit,
        'entrypoint_argv':[sys.executable,'-m','smart_swarm.lab_facade'],'environment':environment})
    os.environ['HOMEBRAIN_LAB_HANDOVER_DIR'] = str(root)
    return Path(cfg['data_root'])


async def readiness(client, lab, snapshot):
    from homebrain.lab.recovery import project_operations
    request = {'contract_version':'homebrain.lab.v1','action':'readiness','project_id':'smart-swarm',
        'session_id':snapshot['session_id'],'target_id':snapshot['task_id'],'expected_revision':snapshot['revision'],
        'idempotency_key':'isolated-common-native-readiness-v2','arguments':{}}
    response = await client.post('/api/lab/v1/actions',json=request)
    response.raise_for_status()
    result = response.json()
    identifier = result['operation_id']
    deadline = time.monotonic()+30
    while result['status']=='pending' and time.monotonic()<deadline:
        await asyncio.sleep(.2)
        await project_operations(lab,snapshot)
        response = await client.get('/api/lab/v1/operations/'+identifier)
        response.raise_for_status()
        result = response.json()
    repeat = await client.post('/api/lab/v1/actions',json=request)
    assert repeat.json()['operation_id']==identifier
    assert result['status']=='accepted',result
    return {'result':result,'duplicate_same_operation':True}


async def component_states(client, data):
    directory = data/'lab'
    directory.mkdir(parents=True,exist_ok=True)
    task = 'component-pilot-1'
    state = {'task_id':task,'status':'placement_recording','task_kind':'component_pilot',
             'studio_dataset_id':'technical-fixture','markers':{},'preexisting_native_episode_ids':[]}
    stages = ['prepare','prepared','record','save','observe','review','retained']
    snapshots = []
    for phase in stages:
        if phase!='prepare':
            atomic(directory/f'{task}.json',state)
        if phase=='record':
            atomic(directory/f'{task}-native-start.json',{'scope':'technical fixture; no native start'})
        if phase=='save':
            atomic(directory/f'{task}-native-finish.json',{'scope':'technical fixture; no native save'})
        if phase=='observe':
            state.update(raw_save={'recording':{'episode_id':'technical-fixture'}},native_episode_id='technical-fixture')
        if phase=='review':
            state.update(status='complete',observed_outcome='placement_failed')
        if phase=='retained':
            state.update(status='incomplete',reason='Technical interruption fixture')
        if phase in ('observe','review','retained'):
            atomic(directory/f'{task}.json',state)
        for _ in range(2):
            response = await client.post('/api/lab/v1/select',json={'project_id':'smart-swarm','task_id':task})
            response.raise_for_status()
            snapshot = response.json()
            assert snapshot['state']==phase,(phase,snapshot)
        snapshots.append(snapshot)
    return snapshots


async def rehearse(args, root):
    sys.path.insert(0,str(args.integration))
    from homebrain.lab.service import Lab
    from homebrain.lab.api import router
    data = registration(args,root)
    lab = Lab({'runtime':str(root)})
    app = FastAPI()
    app.include_router(router(lab,'technical-fixture-cookie'))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://fixture') as client:
            selected = await client.post('/api/lab/v1/select',json={'project_id':'smart-swarm','task_id':'station-setup'})
            selected.raise_for_status()
            native = await readiness(client,lab,selected.json())
            snapshots = await component_states(client,data)
            from smart_swarm.lab_attempts import replace
            replacement = replace({'data_root':data},'component-pilot-1',{'reason_code':'technical_invalidity'})
            from smart_swarm.lab_progress import progress
            return {'scope':'isolated common HTTP router and real peer subprocess; technical journals',
                'native_readiness':native,'component_snapshots':snapshots,'replacement':replacement,
                'progress':progress({'data_root':data}),'actuator_commands':0,'physical_recordings_added':0,
                'frontend_browser_journey':'not executed; frontend owner gates remain separate',
                'integration_commit':subprocess.check_output(['git','-C',str(args.integration),'rev-parse','HEAD'],text=True).strip(),
                'integration_dirty':bool(subprocess.check_output(['git','-C',str(args.integration),'status','--porcelain'],text=True).strip())}
    finally:
        await lab.swarm.close()
        await lab.native.client.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix='swarm-gateway-v2-') as temporary:
        report = asyncio.run(rehearse(args,Path(temporary)))
    atomic(args.output,report)
    print(json.dumps({'component_states':len(report['component_snapshots']),'native_readiness':'accepted',
                      'physical_recordings_added':0}))


if __name__=='__main__':
    main()
