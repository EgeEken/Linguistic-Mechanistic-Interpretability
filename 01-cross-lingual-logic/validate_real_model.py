"""Development-only precision and intervention checks on the real smoke checkpoint."""

import argparse
import gc
import time
from pathlib import Path

import torch

from logic_study.data import generate, rows, write_json
from logic_study.experiment import random_replacement
from logic_study.model import Runner

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def validate(dtype):
    start = time.monotonic()
    r = Runner.load(MODEL, REVISION, "cpu", dtype)
    items = [r.prepare(x) for x in rows(generate(5, 10, 42))]
    target = next(x for x in items if x["split"] == "dev" and x["language"] == "en" and x["condition"] == "corrupt")
    counterpart = next(x for x in items if x["id"] == target["id"] and x["language"] == "en" and x["condition"] == "corrupt" and x["variant"] != target["variant"])
    source = next(x for x in items if x["id"] == target["id"] and x["language"] == "tr" and x["condition"] == "clean")
    layers = [0, len(r.layers) // 2, len(r.layers) - 1]
    tol = 0.08 if dtype == "bfloat16" else 0.0001
    checks = []

    def compare(name, a, b, atol=tol, rtol=0):
        a, b = a.float(), b.float()
        checks.append({"check": name, "max_abs_difference": float((a - b).abs().max()),
                       "relative_l2": float((a - b).norm() / a.norm().clamp_min(1e-12)),
                       "atol": atol, "rtol": rtol,
                       "passed": bool(torch.allclose(a, b, atol=atol, rtol=rtol))})

    plain, _ = r.forward([target])
    captured, states = r.forward([target], capture=layers)
    _, other = r.forward([counterpart], capture=layers)
    prefix = {**target, "ids": target["ids"][:target["position"] + 1]}
    source_prefix = {**source, "ids": source["ids"][:source["position"] + 1]}
    _, prefixes = r.forward([prefix, source_prefix], capture=layers)
    with torch.inference_mode():
        direct = r.model(input_ids=torch.tensor([target["ids"]]), use_cache=False,
                         logits_to_keep=1).logits[0, -1, r.label_ids].float().cpu()
    compare("direct_model_vs_runner_logits", plain[0], direct)
    compare("no_hook_vs_capture_logits", plain, captured)
    for layer in layers:
        compare(f"prefix_vs_full_{layer}", states[layer], prefixes[layer][:1], tol, tol)
        compare(f"continuation_invariance_{layer}", states[layer], other[layer], tol, tol)
        identity, _ = r.forward([target], patch_layer=layer, replacements=states[layer])
        compare(f"identity_{layer}", plain, identity)
        clean, corrupt = prefixes[layer][1], states[layer][0]
        rand = random_replacement(clean, corrupt, 42)
        compare(f"random_displacement_norm_{layer}", (clean.float() - corrupt.float()).norm(),
                (rand.float() - corrupt.float()).norm(), tol, tol)
    patched, _ = r.forward([target], patch_layer=layers[1], replacements=prefixes[layers[1]][1:2])
    null, _ = r.forward([target], patch_layer=layers[-1], replacements=prefixes[layers[-1]][1:2])
    compare("final_layer_null", plain, null)
    result = {"dtype": dtype, "model": MODEL, "revision": REVISION, "label_ids": r.label_ids,
              "prepared_prompts": len(items), "id": target["id"], "layers": layers,
              "checks": checks, "mid_transfer_max_abs_logit_change": float((patched - plain).abs().max()),
              "elapsed_seconds": time.monotonic() - start}
    del r
    gc.collect()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for dtype in ("bfloat16", "float32"):
        result = validate(dtype)
        results.append(result)
        write_json(args.output, results)
        print(dtype, "failed:", [x["check"] for x in result["checks"] if not x["passed"]], flush=True)
