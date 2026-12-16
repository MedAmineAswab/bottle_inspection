import json

import torch

from src.patchcore_backend import run_pipeline
from tests.test_pipeline import CONFIG, _png


def test_run_pipeline_returns_unbatched_tensors(tmp_path):
    torch.save(torch.randn(50, 1536), tmp_path / "memory_bank.pt")
    config = dict(CONFIG, memory_bank={"file": "memory_bank.pt", "shape": [50, 1536], "sha256": None})
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    label, mask, score = run_pipeline(_png(), tmp_path, pretrained=False)

    assert label.shape == ()                         # tenseur sans dimension
    assert mask.shape == (224, 224)
    assert set(torch.unique(mask).tolist()) <= {0, 1}
    assert score.shape == ()