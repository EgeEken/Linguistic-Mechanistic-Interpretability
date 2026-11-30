import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "01-cross-lingual-logic")]

from research_shared.logic_cli import common_arguments, finalize, execute, QWEN
from symbolic_data import FORMATS, generate, rows
from symbolic_analysis import analyze


def main():
    parser = argparse.ArgumentParser(description="Study 3: symbolic and natural-language inference")
    parser.add_argument("stage", choices=("generate","baseline","representations","patch","analyze","run"))
    common_arguments(parser,QWEN)
    parser.add_argument("--source-data", type=Path, help="Reuse Study 1 dataset.json exactly")
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    args = finalize(parser.parse_args())
    if len(set(args.formats)) != len(args.formats) or len(args.formats)<2:
        parser.error("Choose at least two distinct formats")
    execute(args,generate,rows,tuple(args.formats),analyze)


if __name__ == "__main__":
    main()
