import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"01-cross-lingual-logic")]

from logic_study.data import generate, rows, write_json
from research_shared.logic_cli import common_arguments, finalize, execute, QWEN, KUMRU, CROISSANT
from lens import PAIRS, lens_run, analyze_lens, compare_runs
from controlled import controlled_run
from logic_compare import compare_logic


def logic_analysis(args,saved,patches,config):
    if config:
        write_json(args.run_dir/"logic_status.json",{"model":saved["meta"]["model"],"formats":config["formats"],
                   "complete":config["complete"],"exploratory":config["exploratory"],"selection":config["selection"]})


def main():
    parser=argparse.ArgumentParser(description="Study 4: language distribution")
    sub=parser.add_subparsers(dest="command",required=True)
    models=(*QWEN,KUMRU,CROISSANT)
    lens=sub.add_parser("lens")
    common_arguments(lens,models)
    lens.add_argument("--pairs",nargs="+",choices=PAIRS,default=PAIRS)
    analyze=sub.add_parser("analyze-lens")
    analyze.add_argument("--run-dir",type=Path,required=True)
    analyze.add_argument("--seed",type=int,default=42)
    analyze.add_argument("--bootstrap",type=int,default=1000)
    compare=sub.add_parser("compare")
    compare.add_argument("--left",type=Path,required=True)
    compare.add_argument("--right",type=Path,required=True)
    compare.add_argument("--output",type=Path,required=True)
    compare.add_argument("--seed",type=int,default=42)
    compare.add_argument("--bootstrap",type=int,default=1000)
    compare_l=sub.add_parser("compare-logic")
    compare_l.add_argument("--left",type=Path,required=True)
    compare_l.add_argument("--right",type=Path,required=True)
    compare_l.add_argument("--output",type=Path,required=True)
    compare_l.add_argument("--seed",type=int,default=42)
    compare_l.add_argument("--bootstrap",type=int,default=1000)
    logic=sub.add_parser("logic")
    logic.add_argument("stage",choices=("generate","baseline","representations","patch","analyze","run"))
    common_arguments(logic,models)
    logic.add_argument("--formats",nargs="+",choices=("en","fr","tr"))
    controlled=sub.add_parser("controlled")
    controlled.add_argument("--run-dir",type=Path,required=True)
    controlled.add_argument("--device",choices=("auto","cpu","cuda","mps"),default="auto")
    controlled.add_argument("--seed",type=int,default=42)
    controlled.add_argument("--seeds",type=int,default=3)
    controlled.add_argument("--steps",type=int,default=2000)
    controlled.add_argument("--train-batch-size",type=int,default=32)
    controlled.add_argument("--lr",type=float,default=0.001)
    controlled.add_argument("--eval-cases",type=int,default=60)
    controlled.add_argument("--shares",type=float,nargs="+",default=[.2,.5,.8])
    args=parser.parse_args()
    if args.command=="lens":
        lens_run(finalize(args))
    elif args.command=="analyze-lens":
        analyze_lens(args.run_dir,args.seed,args.bootstrap)
    elif args.command=="compare":
        compare_runs(args.left,args.right,args.output,args.seed,args.bootstrap)
    elif args.command=="compare-logic":
        compare_logic(args.left,args.right,args.output,args.seed,args.bootstrap)
    elif args.command=="controlled":
        controlled_run(args)
    else:
        args=finalize(args)
        formats=tuple(args.formats or (("en","tr") if args.model==KUMRU else ("en","fr") if args.model==CROISSANT else ("en","fr","tr")))
        if len(formats)<2 or len(set(formats))!=len(formats):
            parser.error("Choose at least two distinct formats")
        execute(args,lambda a:generate(a.n_dev,a.n_test,a.seed),rows,formats,logic_analysis)


if __name__=="__main__":
    main()
