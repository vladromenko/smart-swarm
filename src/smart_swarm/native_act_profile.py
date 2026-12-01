"""Inspect and reuse the installed Studio ACT profile without rewriting its architecture."""
from pathlib import Path
from .episode import load, sha
from .physical_motor_dataset import CAMERA_KEYS


def inspect(directory):
    directory = Path(directory)
    config = load(directory/'config.json')
    adapter = load(directory/'object_adapter.json')
    inputs, outputs = config['input_features'], config['output_features']
    cameras = [key for key, value in inputs.items() if value['type']=='VISUAL']
    if (config['type']!='act' or inputs['observation.state']['shape']!=[6]
            or outputs['action']['shape']!=[6] or adapter.get('mode')!='rgb_state'
            or not cameras or not set(cameras).issubset(CAMERA_KEYS)
            or set(inputs)!={'observation.state',*cameras}):
        raise ValueError('Historical ACT requires native six-joint RGB/state observations and actions')
    sizes = {tuple(inputs[key]['shape']) for key in cameras}
    if len(sizes)!=1 or next(iter(sizes))!=(3,256,256):
        raise ValueError('This reviewed native ACT profile requires original 256-square RGB features')
    if (config['chunk_size']!=50 or config['n_action_steps']!=50
            or config['temporal_ensemble_coeff'] is not None):
        raise ValueError('Historical ACT must retain the repaired 50-step non-ensemble execution profile')
    artifacts = processor_artifacts(directory)
    files = {'config.json','model.safetensors','object_adapter.json',*artifacts}
    if (directory/'lineage.json').is_file():
        files.add('lineage.json')
    hashes = {name:sha(directory/name) for name in sorted(files)}
    manifest_hash = verify_manifest(directory,hashes)
    return {'checkpoint_manifest_sha256':manifest_hash,'kind':'native-studio-act-rgb-state-v1','cameras':cameras,'chunk_size':50,
            'image_size':256,'reader_resize':False,'normalization_source':'initial native checkpoint processors',
            'files':hashes}


def processor_artifacts(directory):
    names = {'policy_preprocessor.json','policy_postprocessor.json'}
    pre = load(directory/'policy_preprocessor.json')['steps']
    boxes = [step['config'] for step in pre if step['registry_name']=='so101_centered_letterbox_processor']
    if boxes!=[{'height':256,'width':256}]:
        raise ValueError('Native ACT requires its original centered letterbox processor')
    for name in tuple(names):
        steps = load(directory/name)['steps']
        states = [step.get('state_file') for step in steps
                  if step['registry_name'] in {'normalizer_processor','unnormalizer_processor'}]
        if len(states)!=1 or not states[0] or Path(states[0]).name!=states[0]:
            raise ValueError('Native ACT requires the original saved normalization state')
        names.add(states[0])
    return names


def verify_manifest(directory, hashes):
    path = directory.parent/'checkpoint.json'
    manifest = load(path)
    if (manifest.get('status')!='complete' or manifest.get('technical_test') is not False
            or manifest.get('step',0)<1 or manifest.get('model_sha256')!=hashes['model.safetensors']
            or any(manifest.get('files_sha256',{}).get(name)!=value for name,value in hashes.items())):
        raise ValueError('Native ACT checkpoint integrity manifest differs from the original saved artifacts')
    return sha(path)


def load_policy(directory, *, device='cpu'):
    inspect(directory)
    from so101_lab.inference import load_checkpoint
    loaded = load_checkpoint(Path(directory),device=device)
    return loaded.policy.float(), loaded.preprocessor, loaded.postprocessor
