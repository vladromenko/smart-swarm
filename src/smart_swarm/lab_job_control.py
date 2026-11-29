"""Inspect or cancel only this project's jobs; native admission remains authoritative."""
import re
from .episode import atomic, load


def directory(config, identifier):
    if not re.fullmatch(r'(native-motor|visual-evidence)-[a-f0-9]{12}',identifier):
        raise ValueError('Unknown owned research job identifier')
    root = (config['data_root']/'training-runs').resolve()
    output = (root/identifier).resolve()
    if output.parent!=root or not output.is_dir():
        raise ValueError('The requested research run does not belong to this project')
    return output


def status(config, identifier):
    output = directory(config,identifier)
    names = ('run.json','progress.json','events_only-progress.json','events_plus_reveal-progress.json')
    return {'run_id':identifier,'receipts':{name:load(output/name) for name in names if (output/name).is_file()},
            'cancellation_requested':(output/'cancel.request').exists(),
            'reservation_authority':'existing Studio ResourceLease; this is not a compute ownership claim'}


def cancel(config, identifier):
    output = directory(config,identifier)
    atomic(output/'cancel.request',{'run_id':identifier,'reason':'Explicit cancellation of this owned research job'})
    return {'status':'cancellation_requested','run_id':identifier,
            'meaning':'The worker stops after its current bounded step and saves resumable optimizer and exposure state'}
