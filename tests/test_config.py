
from pathlib import Path
from fretvision.config import load_config

def test_default_config():
    cfg = load_config(Path(__file__).parents[1] / "config" / "default.yaml")
    assert "front" in cfg["cameras"] and "headstock" in cfg["cameras"]
