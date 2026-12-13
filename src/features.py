import json

import polars as pl

IDENTITY = ["user_id", "anchor_item_id", "anchor_view_offset_us"]
PAIR = ["request_id", "item_id"]


class Features:
    """Сопоставляем исходные признаки с выдачей генераторов."""

    def __init__(self, root, config):
        self.root = root
        self.names = json.loads((root / "feature_columns.json").read_text("utf-8"))
        groups = json.loads((root / "feature_groups.json").read_text("utf-8"))
        original = {c for cols in groups.values() for c in cols}
        self.extra = [c for c in self.names if c not in original]
        self.query = [c for g in config["query_groups"] for c in groups[g]]

    def training(self, name, offset):
        """Добавляем новые признаки к исходным обучающим парам."""
        path = self.root / name
        mapping = pl.read_parquet(path / "queries.parquet", columns=IDENTITY + ["request_id"])
        mapping = mapping.unique(subset=IDENTITY).rename({"request_id": "fusion_id"})
        extra = pl.read_parquet(path / "rank_features.parquet", columns=PAIR + self.extra)
        original = pl.read_parquet(path / "original.parquet")
        frame = (
            original.join(mapping, on=IDENTITY, how="left")
            .join(extra.rename({"request_id": "fusion_id"}), on=["fusion_id", "item_id"], how="left")
            .sort("request_id")
        )
        if frame.height != original.height:
            raise ValueError("При соединении появились дубликаты")
        return frame.select(
            (pl.col("request_id").rle_id().cast(pl.UInt64) + offset).alias("group_id"),
            pl.col(["target", *self.names]).cast(pl.Float32),
        )

    def lookup(self, name):
        """Разделяем признаки запроса и признаки пары."""
        path = self.root / name
        current = pl.read_parquet_schema(path / "rank_features.parquet")
        pair = [c for c in self.names if c not in current and c not in self.query]
        mapping = pl.read_parquet(path / "queries.parquet", columns=IDENTITY + ["request_id"])
        legacy = (
            pl.scan_parquet(path / "original.parquet")
            .select(*IDENTITY, "item_id", pl.col(self.query + pair).cast(pl.Float32))
            .join(mapping.lazy(), on=IDENTITY)
            .select(*PAIR, *self.query, *pair)
            .collect(engine="streaming")
        )
        queries = legacy.select("request_id", *self.query).unique("request_id", keep="first")
        pairs = legacy.select(*PAIR, *pair).unique(PAIR, keep="first")
        return queries, pairs
