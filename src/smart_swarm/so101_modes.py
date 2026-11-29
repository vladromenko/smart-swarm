"""Explicit native input provenance; manual qualification never inherits leader evidence."""
from .episode import load

MODES = ('leader','manual')


def mode(value='leader'):
    if value not in MODES:
        raise ValueError('SO101 input_mode must be leader or manual')
    return value


def selected(config):
    root=config.get('data_root')
    path=root/'lab/attended-window.json' if root else None
    return mode(load(path).get('input_mode','leader')) if path and path.is_file() else 'leader'


def arms(input_mode):
    return ('follower',) if mode(input_mode)=='manual' else ('leader','follower')


def devices(input_mode):
    return (*arms(input_mode),'wrist','top')


def episode_mode(episode):
    values=[value for value in (episode.get('input_mode'),episode.get('settings',{}).get('input_mode'),
            episode.get('provenance',{}).get('input_mode')) if value is not None]
    if len(set(values))>1:
        raise ValueError('Native episode input_mode provenance disagrees')
    return mode(values[0] if values else 'leader')


def requirements(input_mode):
    input_mode=mode(input_mode)
    return {'selected':input_mode,'supported':list(MODES),'required_devices':list(devices(input_mode)),
            'required_calibration_arms':list(arms(input_mode)),
            'qualification':'current boot attended native '+('manual jog and gripper' if input_mode=='manual' else 'leader following')+' plus STOP',
            'switching':'Explicit native mode selection clears held input and requires re-enabling; each mode has its own qualification.'}
