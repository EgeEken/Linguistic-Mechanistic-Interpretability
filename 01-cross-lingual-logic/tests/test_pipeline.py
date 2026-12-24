from types import SimpleNamespace

import torch

from logic_study import experiment
from logic_study.analysis import analyze
from logic_study.data import LABELS, generate, read_json


class MockRunner:
    """Deterministic stand-in for I/O and experiment plumbing, not model evidence."""
    device = torch.device("cpu")
    layers = [None] * 3
    label_ids = [0, 1, 2]
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="mock"))

    def prepare(self, row):
        return {**row, "ids": list(map(ord, row["prompt"])), "position": len(row["prefix"]) - 1}

    def state(self, item, layer):
        return torch.tensor([item["fact"], item["position"] / 100, layer], dtype=torch.float32)

    def forward(self, items, capture=(), patch_layer=None, replacements=None):
        logits = torch.zeros(len(items), 3)
        for i, item in enumerate(items):
            logits[i, LABELS.index(item["answer"])] = 2
            if patch_layer is not None and patch_layer != len(self.layers) - 1:
                logits[i, 0] += (replacements[i] - self.state(item, patch_layer)).sum()
        cache = {layer: torch.stack([self.state(item, layer) for item in items]) for layer in capture}
        return logits, cache


def test_pipeline_and_resume(tmp_path, monkeypatch):
    runner = MockRunner()
    monkeypatch.setattr(experiment, "get_runner", lambda *a: (runner, "float32"))
    args = SimpleNamespace(model="mock", revision="mock", device="cpu", dtype="float32",
                           batch_size=8, min_dev_accuracy=0.60, allow_low_accuracy=False,
                           selection="all", max_instances=2, seed=42, layer_stride=1)
    dataset = generate(10, 30, 42)
    with monkeypatch.context() as m:
        m.setattr(experiment.importlib.metadata, "version", lambda _: "mock")
        experiment.baseline(args, dataset, tmp_path)
    config = experiment.patch(args, dataset, tmp_path)
    analyze(tmp_path, n_boot=20)
    result = read_json(tmp_path / "hypotheses.json")
    assert result["complete"] and result["exploratory"]
    assert result["selection"]["selected_ids"] == 2
    assert config["layers"] == [0, 1, 2]
    checks = read_json(tmp_path / "sanity_checks.json")["checks"]
    assert all(check["passed"] for check in checks)
    assert any(check["check"] == "final_layer_null_logits" for check in checks)
    files = list((tmp_path / "patches").glob("*.csv"))
    assert len(files) == 3
    before = {f.name: f.read_bytes() for f in files}
    experiment.patch(args, dataset, tmp_path)
    assert before == {f.name: f.read_bytes() for f in files}
    assert (tmp_path / "baseline.png").exists()
    assert (tmp_path / "layer_transfer.png").exists()
    assert (tmp_path / "patch_summary.csv").exists()
