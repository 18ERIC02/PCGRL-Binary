"""Fresh Python learner entry point. Lock before importing Torch/SB3."""
import argparse
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from pcgrl_runtime_io import TrainingLock,contained,ROOT,read_json
from pcgrl_config import validate_run

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--session',required=True)
    parser.add_argument('--resume');parser.add_argument('--validation-limit',type=int);parser.add_argument('--review-smoke',action='store_true')
    args=parser.parse_args();run,meta=validate_run(args.run)
    session=contained(args.session,run/'sessions')
    with TrainingLock():
        from pcgrl_engine import run as execute
        return execute(run,meta,session,args.resume,args.validation_limit,args.review_smoke)
if __name__=='__main__':sys.exit(main())
