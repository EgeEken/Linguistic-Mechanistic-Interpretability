import argparse
from pathlib import Path

from .data import generate, read_json, write_json

PROFILES = {
    "smoke": (10, 30, 2, 14),
    "pilot": (60, 120, 12, 4),
    "full": (100, 500, 60, 1),
}
MODELS = ("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-0.6B-Base")


def main():
    parser = argparse.ArgumentParser(description="Study 1: cross-lingual logical inference")
    parser.add_argument("stage", choices=("generate", "baseline", "patch", "analyze", "run"))
    parser.add_argument("--profile", choices=PROFILES, default="pilot")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-dev", type=int)
    parser.add_argument("--n-test", type=int)
    parser.add_argument("--max-instances", type=int, help="Cap selected underlying instances; 0 = all")
    parser.add_argument("--layer-stride", type=int)
    parser.add_argument("--selection", choices=("correct", "all"), default="correct")
    parser.add_argument("--min-dev-accuracy", type=float, default=0.60)
    parser.add_argument("--allow-low-accuracy", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    dev, test, limit, stride = PROFILES[args.profile]
    for name, default in (("n_dev", dev), ("n_test", test), ("max_instances", limit), ("layer_stride", stride)):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if min(args.batch_size, args.layer_stride, args.bootstrap) <= 0 or args.max_instances < 0:
        parser.error("Invalid batch size, layer stride, bootstrap count or instance limit")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / "dataset.json"
    baseline_path = directory / "baseline.json"
    if args.stage in ("generate", "run"):
        dataset = generate(args.n_dev, args.n_test, args.seed)
        if data_path.exists() and read_json(data_path) != dataset:
            # JSON loads rules as lists, so compare canonical serialization.
            import json
            if json.dumps(read_json(data_path), sort_keys=True) != json.dumps(dataset, sort_keys=True):
                parser.error("Dataset already exists with different settings; use a new run directory")
        if not data_path.exists():
            write_json(data_path, dataset)
        print(f"Dataset: {args.n_dev} development + {args.n_test} test instances")
    if args.stage in ("baseline", "run"):
        from .experiment import baseline, dataset_hash, resolve_device
        dataset = read_json(data_path)
        if not baseline_path.exists():
            baseline(args, dataset, directory)
        else:
            meta = read_json(baseline_path)["meta"]
            device, dtype = resolve_device(args.device, args.dtype)
            if (meta["model"] != args.model or meta["dataset_hash"] != dataset_hash(dataset)
                    or (args.revision != "main" and meta["revision"] != args.revision)
                    or (meta["device"], meta["dtype"], meta["batch_size"]) != (device, dtype, args.batch_size)):
                parser.error("Existing baseline does not match model, dataset or inference settings")
            print("Using existing baseline")
    if args.stage in ("patch", "run"):
        from .experiment import patch
        from .analysis import analyze
        analyze(directory, args.seed, args.bootstrap)
        patch(args, read_json(data_path), directory)
    if args.stage in ("analyze", "run"):
        from .analysis import analyze
        analyze(directory, args.seed, args.bootstrap)


if __name__ == "__main__":
    main()
