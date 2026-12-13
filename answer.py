import argparse
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import yaml

from src.features import Features
from src.metrics import evaluate
from src.ranking import fit, predict
from src.submission import submit


def run(mode="predict", data=None, output=None, model=None, config=None):
    """Запускаем обучение, оценку или подготовку ответа."""
    settings = Path(config) if config else Path(__file__).parent / "configs/run.yaml"
    cfg = yaml.safe_load(settings.read_text("utf-8"))
    root = Path(data or cfg["data"])
    features = Features(root, cfg)
    defaults = {"predict": cfg["output"], "evaluate": "metrics.json", "train": "retrained.cbm"}
    destination = Path(output or defaults[mode])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "train":
        fit(features, cfg, destination)
    else:
        checkpoint = Path(model) if model else root / cfg["model"]
        name = "validation" if mode == "evaluate" else "test"
        ranked = predict(features, cfg, checkpoint, name)
        if mode == "evaluate":
            targets = pl.read_parquet(root / "validation/targets.parquet")
            size = pq.read_metadata(root / "catalog.parquet").num_rows
            metrics = evaluate(ranked, targets, size)
            print(json.dumps(metrics, indent=2))
            destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        else:
            submit(root, ranked, cfg, destination)
    return destination


def main():
    """Читаем параметры командной строки."""
    parser = argparse.ArgumentParser(description="Ранжирование объявлений Avito")
    parser.add_argument("mode", choices=["predict", "evaluate", "train"], nargs="?", default="predict")
    for key in ("config", "data", "output", "model"):
        parser.add_argument("--" + key, type=Path)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
