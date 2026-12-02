"""Generate canonical operator fixtures; these journals never represent hardware results."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from smart_swarm.episode import atomic,load
from smart_swarm.lab_api import HomebrainProject
from smart_swarm.lab_cards import all_cards


def relocation(root):
    config = {'data_root':root}
    project = HomebrainProject(config)
    card = all_cards(config)[0]
    path = root/'physical-stories'/card['story_id']/'trial.json'
    path.parent.mkdir(parents=True)
    atomic(path,{'card':card,'status':'recording','studio_dataset_id':'technical-fixture',
        'markers':{'placement_closed':{'monotonic_ns':100,'assistance':'attended_native_motion',
                                     'observed_placement_outcome':'placement_succeeded'}},
        'relocation_prompt_opened':{'monotonic_ns':200}})
    result = project.snapshot(card['story_id'])
    result['recording'] = {'active':False,'state':'idle','scope':'explicit technical fixture'}
    project.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gateway-report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    report = load(args.gateway_report)
    payload = {'scope':'technical state/readback fixtures, no physical acquisition or admission',
               'operator_metadata_version':'smart-swarm.operator.v1','snapshots':report['component_snapshots'],
               'progress':report['progress'],'replacement':report['replacement']}
    atomic(args.output/'operator-workflow-v1.json',payload)
    with TemporaryDirectory(prefix='swarm-relocation-fixture-') as folder:
        snapshot = relocation(Path(folder))
    atomic(args.output/'relocation-studio-idle.json',snapshot)
    print(json.dumps({'component_states':len(payload['snapshots']),'relocation_action':'mark',
                      'studio_writer':'idle','physical_results':0}))


if __name__=='__main__':
    main()
