"""Bounded resumable native training using the existing Studio compute reservation."""
import argparse
from pathlib import Path
import sys
import signal
from uuid import uuid4
import time
from smart_swarm.cli import settings
from smart_swarm.episode import atomic
from smart_swarm.physical_training import native_train
from smart_swarm.research_jobs import admitted, execute
from smart_swarm.training import offline


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',choices=('act','smolvla'),default='act')
    parser.add_argument('--technical',action='store_true')
    parser.add_argument('--updates',type=int,default=1)
    parser.add_argument('--wall-seconds',type=int,default=90)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--backbone',type=Path)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--validation-every',type=int,default=250)
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    return parser.parse_args()


def parent(args):
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with admitted(settings(),'smart-swarm-native-motor-training',archive_only=True) as (grant,heartbeat):
        receipt = args.output.with_name(args.output.name+'-reservation-'+uuid4().hex[:8]+'.json')
        atomic(receipt,grant)
        command = [sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
        env = {**offline(),'SMART_SWARM_RESOURCE_RECEIPT':str(receipt)}
        with args.output.with_suffix('.log').open('a' if args.resume else 'x') as stream:
            code = execute(command,env,stream,time.monotonic()+args.wall_seconds+15,heartbeat)
        if code:
            raise RuntimeError(f'Native training worker failed with exit code {code}')


def main():
    args = arguments()
    if args.worker:
        options = vars(args).copy()
        for key in ('worker','corpus','output'):
            options.pop(key)
        native_train(args.corpus,args.output,**options)
    else:
        parent(args)


def cancel_signal(*_):
    raise SystemExit(130)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,cancel_signal)
    main()
