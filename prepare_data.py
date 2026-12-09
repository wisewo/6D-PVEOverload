#!/usr/bin/env python3
"""Create a compact, verified v1.6 sample cache for one dataset."""
import argparse
from pathlib import Path
from data_pipeline import prepare

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['alibaba','borg'],required=True)
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--memory',default='3GB')
    args=p.parse_args()
    prepare(args.dataset,args.input_dir,args.output_dir,threads=args.threads,memory=args.memory)
