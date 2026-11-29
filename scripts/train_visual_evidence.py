"""Prepare and fit two causal visual evidence heads under one existing native CPU grant."""
import argparse
from pathlib import Path
import sys
import signal
from uuid import uuid4
import time
from smart_swarm.cli import settings
from smart_swarm.episode import atomic,sha
from smart_swarm.research_jobs import admitted, execute
from smart_swarm.training import offline


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--technical',action='store_true')
    parser.add_argument('--updates',type=int,default=120)
    parser.add_argument('--wall-seconds',type=int,default=1800)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = arguments()
    if not 1<=args.updates<=120 or not 1<=args.wall_seconds<=1800 or args.stop_after is not None and args.stop_after<1:
        raise ValueError('Evidence pilot caps are 120 opportunities per model and 1800 seconds combined')
    if args.worker:
        from smart_swarm.evidence_adaptation import run
        started = time.monotonic()
        prepare_inputs(args)
        run(args.data,args.output,updates=args.updates,wall_seconds=args.wall_seconds,resume=args.resume,
            stop_after=args.stop_after,elapsed_initial=time.monotonic()-started)
    else:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with admitted(settings(),'smart-swarm-visual-evidence-adaptation',archive_only=True) as (grant,heartbeat):
            receipt = args.output.with_name(args.output.name+'-reservation-'+uuid4().hex[:8]+'.json')
            atomic(receipt,grant)
            command = [sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
            env = {**offline(),'SMART_SWARM_RESOURCE_RECEIPT':str(receipt)}
            with args.output.with_suffix('.log').open('a' if args.resume else 'x') as stream:
                code = execute(command,env,stream,time.monotonic()+args.wall_seconds+15,heartbeat)
            if code:
                raise RuntimeError(f'Evidence training failed with exit code {code}')


def prepare_inputs(args):
    from smart_swarm.evidence_adaptation_data import prepare,prepared
    if args.data.is_dir():
        report,rows,features=prepared(args.data)
        if report['source_corpus_sha256']!=sha(args.corpus) or report['encoder_sha256']!=sha(args.weights) or report['technical_only'] is not args.technical:
            raise ValueError('Prepared evidence differs from the requested corpus, frozen encoder or source namespace')
        return report
    if args.resume:raise ValueError('Resume requires the original hashed prepared evidence directory')
    return prepare(args.corpus,args.data,args.weights,technical=args.technical)


def cancel_signal(*_):
    raise SystemExit(130)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,cancel_signal)
    main()
