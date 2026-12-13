import numpy as np
import polars as pl

from .features import PAIR


def evaluate(ranked, targets, catalog_size):
    """Усредняем метрики по всем запросам с целями."""
    ranked = ranked.with_columns(pl.col("item_id").cum_count().over("request_id").alias("pos"))
    pos = pl.col("pos")
    hits = (
        ranked.join(targets, on=PAIR, how="semi")
        .group_by("request_id")
        .agg(
            *[(pos <= k).sum().alias(str(k)) for k in (10, 100, 500)],
            (1 / (pos.cast(pl.Float64) + 1).log(2)).filter(pos <= 10).sum().alias("dcg"),
        )
    )
    stats = targets.group_by("request_id").len().join(hits, on="request_id", how="left").fill_null(0)
    ideal = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, 12)))]
    count = stats["len"].to_numpy()
    result = {"NDCG@10": float(np.mean(stats["dcg"].to_numpy() / ideal[np.minimum(count, 10)]))}
    for k in (10, 100, 500):
        values = stats[str(k)].to_numpy()
        result[f"Recall@{k}"] = float(np.mean(values / count))
        result[f"HitRate@{k}"] = float(np.mean(values > 0))
    result["Coverage"] = ranked.filter(pos <= 100)["item_id"].n_unique() / catalog_size
    return result
