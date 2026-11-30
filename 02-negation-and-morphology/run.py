import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "01-cross-lingual-logic")]

from research_shared.logic_cli import common_arguments, finalize, execute, QWEN, KUMRU
from negation_data import FORMATS, generate, rows
from negation_analysis import analyze


def main():
    parser = argparse.ArgumentParser(description="Study 2: negation and morphology")
    parser.add_argument("stage", choices=("generate", "baseline", "representations", "patch", "analyze", "run"))
    common_arguments(parser, (*QWEN, KUMRU))
    parser.add_argument("--task", choices=("inference", "polarity"), default="inference")
    parser.add_argument("--position", choices=("end", "focus"), default="end")
    parser.add_argument("--formats", nargs="+", choices=FORMATS)
    parser.add_argument("--compare", type=Path, help="Other checkpoint run directory for H3")
    args = finalize(parser.parse_args())
    formats = tuple(args.formats or (("tr_suffix", "tr_degil") if args.model == KUMRU else FORMATS))
    if len(set(formats)) != len(formats) or len(formats) < 2:
        parser.error("Choose at least two distinct formats")
    execute(args, generate, rows, formats, analyze)


if __name__ == "__main__":
    main()
