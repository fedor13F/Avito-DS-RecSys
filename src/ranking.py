import numpy as np
import polars as pl
import pyarrow.parquet as pq
from catboost import CatBoostRanker, Pool

from .features import PAIR


def fit(features, config, destination):
    """Обучаем один ранкер на двух временных окнах."""
    parts = []
    offset = 0
    for name in config["train_windows"]:
        part = features.training(name, offset)
        parts.append(part)
        offset += part.height
    data = pl.concat(parts)
    pool = Pool(
        data.select(features.names).to_numpy(order="fortran"),
        label=data["target"].to_numpy(),
        group_id=data["group_id"].to_numpy(),
        feature_names=features.names,
        thread_count=config["threads"],
    )
    model = CatBoostRanker(**config["ranker"])
    model.fit(pool)
    model.save_model(str(destination))


def predict(features, config, checkpoint, name):
    """Считаем оценки порциями и упорядочиваем выдачу."""
    model = CatBoostRanker()
    model.load_model(str(checkpoint))
    if model.feature_names_ != features.names:
        raise ValueError("Порядок признаков отличается от модели")
    queries, pairs = features.lookup(name)
    source = pq.ParquetFile(features.root / name / "rank_features.parquet")
    parts = []
    for raw in source.iter_batches(batch_size=config["batch_size"]):
        batch = (
            pl.from_arrow(raw)
            .join(queries, on="request_id", how="left", maintain_order="left")
            .join(pairs, on=PAIR, how="left", maintain_order="left")
        )
        matrix = batch.select(pl.col(features.names).cast(pl.Float32)).to_numpy(order="fortran")
        scores = model.predict(matrix, thread_count=config["threads"])
        parts.append(batch.select(*PAIR, "rank").with_columns(pl.Series("score", scores.astype(np.float32))))
    return pl.concat(parts).sort(
        ["request_id", "score", "rank", "item_id"], descending=[False, True, False, False]
    )
