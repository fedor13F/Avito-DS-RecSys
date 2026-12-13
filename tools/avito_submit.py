"""Инференс iALS + личная история + CatBoost для requests.parquet."""
import gc
import os
import random
from pathlib import Path
import numpy as np
import polars as pl
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
pl.Config.set_tbl_cols(20)
pl.Config.set_tbl_rows(30)
import psutil
from numba import njit, prange
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

US_PER_HOUR = 60 * 60 * 1_000_000
US_PER_DAY = 24 * US_PER_HOUR
QUERY_WINDOW_US = 6 * US_PER_HOUR
GROUP_COLS = ["microcat_id", "region_id"]
HISTORY_LOOKBACK_US = 7 * US_PER_DAY
CANDIDATE_LIMIT = 100
ALS_FACTORS = 256
ALS_REGULARIZATION = 1.0
ALS_ALPHA = 40.0
ALS_ITERATIONS = 5
ALS_POOL_SIZE = 200
ALS_SEARCH_BATCH_SIZE = 128


def normalize_embeddings(vectors):
    """Выполняет L2-нормализацию эмбеддингов."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(norms, 1e-12)
    return vectors


def search_als_neighbors(groups, item_factors, top_k, batch_size):
    """Находит ближайших соседей внутри микрокатегории и региона."""
    result_anchors = []
    result_candidates = []
    for group in tqdm(
        groups.iter_rows(named=True),
        total=groups.height,
        desc="Поиск соседей ALS",
    ):
        item_ids = np.asarray(group["item_ids"], dtype=np.int32)
        item_idx = np.asarray(group["item_indices"], dtype=np.int32)
        anchor_ids = np.asarray(group["anchor_ids"], dtype=np.int32)
        anchor_idx = np.asarray(group["anchor_indices"], dtype=np.int32)
        k = min(top_k, len(item_ids) - 1)
        if k <= 0:
            continue
        candidate_vectors = normalize_embeddings(item_factors[item_idx])
        for start in range(0, len(anchor_ids), batch_size):
            end = start + batch_size
            batch_ids = anchor_ids[start:end]
            batch_idx = anchor_idx[start:end]
            query_vectors = normalize_embeddings(item_factors[batch_idx])
            scores = query_vectors @ candidate_vectors.T
            # Исключаем само опорное объявление
            scores[batch_ids[:, None] == item_ids[None, :]] = -np.inf
            # Находим top-k без полной сортировки всех кандидатов
            top_indices = np.argpartition(
                scores,
                kth=scores.shape[1] - k,
                axis=1,
            )[:, -k:].copy()
            top_scores = np.take_along_axis(scores, top_indices, axis=1)
            order = np.lexsort(
                (item_ids[top_indices], -top_scores),
                axis=1,
            )
            sorted_indices = np.take_along_axis(top_indices, order, axis=1)
            result_anchors.extend(batch_ids.tolist())
            result_candidates.extend(item_ids[sorted_indices].tolist())
    return pl.DataFrame(
        {
            "anchor_item_id": result_anchors,
            "candidate_ids": result_candidates,
        },
        schema={
            "anchor_item_id": pl.Int32,
            "candidate_ids": pl.List(pl.Int32),
        },
    )


ALS_FEATURE_BATCH_SIZE = 25_000


def lookup_indices(ids, known_ids):
    """Находит индексы идентификаторов в отсортированном массиве."""
    indices = np.searchsorted(known_ids, ids)
    indices = np.minimum(indices, len(known_ids) - 1)
    known = known_ids[indices] == ids
    return indices, known


def compute_als_features(
    candidates,
    queries,
    model,
    user_ids,
    item_ids,
    batch_size=ALS_FEATURE_BATCH_SIZE,
):
    """Рассчитывает признаки ALS для пар «запрос — кандидат»."""
    pairs = candidates.select("request_id", "item_id").join(
        queries.select(
            "request_id",
            "user_id",
            "anchor_item_id",
        ),
        on="request_id",
        how="left",
        validate="m:1",
    )
    assert pairs["user_id"].null_count() == 0
    assert pairs["anchor_item_id"].null_count() == 0
    results = []
    for batch in tqdm(
        pairs.iter_slices(batch_size),
        total=(pairs.height + batch_size - 1) // batch_size,
        desc="Расчёт признаков ALS",
    ):
        user_idx, has_user = lookup_indices(
            batch["user_id"].to_numpy(),
            user_ids,
        )
        anchor_idx, has_anchor = lookup_indices(
            batch["anchor_item_id"].to_numpy(),
            item_ids,
        )
        item_idx, has_item = lookup_indices(
            batch["item_id"].to_numpy(),
            item_ids,
        )
        # Получаем эмбеддинги
        u = model.user_factors[user_idx]
        y = model.item_factors[anchor_idx]
        x = model.item_factors[item_idx]
        # Нормы эмбеддингов
        user_norm = np.linalg.norm(u, axis=1)
        anchor_norm = np.linalg.norm(y, axis=1)
        item_norm = np.linalg.norm(x, axis=1)
        # Скалярные произведения
        user_item_score = np.einsum("ij,ij->i", u, x)
        anchor_item_score = np.einsum("ij,ij->i", y, x)
        # Косинусное сходство
        user_item_cosine = user_item_score / np.maximum(user_norm * item_norm, 1e-12)
        anchor_item_cosine = anchor_item_score / np.maximum(
            anchor_norm * item_norm, 1e-12
        )
        # Маски отсутствующих эмбеддингов
        user_item_mask = has_user & has_item
        anchor_item_mask = has_anchor & has_item
        user_item_score[~user_item_mask] = np.nan
        user_item_cosine[~user_item_mask] = np.nan
        anchor_item_score[~anchor_item_mask] = np.nan
        anchor_item_cosine[~anchor_item_mask] = np.nan
        user_norm[~has_user] = np.nan
        item_norm[~has_item] = np.nan
        results.append(
            pl.DataFrame(
                {
                    "request_id": batch["request_id"],
                    "item_id": batch["item_id"],
                    "als_user_item_score": user_item_score,
                    "als_user_item_cosine": user_item_cosine,
                    "als_anchor_item_score": anchor_item_score,
                    "als_anchor_item_cosine": anchor_item_cosine,
                    "als_user_norm": user_norm,
                    "als_item_norm": item_norm,
                    "has_user_embedding": has_user.astype(np.int8),
                    "has_anchor_embedding": has_anchor.astype(np.int8),
                    "has_item_embedding": has_item.astype(np.int8),
                }
            )
        )
    return pl.concat(results)


def compute_user_item_features(candidate_context, events):
    """Рассчитывает признаки взаимодействия покупателя с кандидатом."""
    is_view = pl.col("event_type") == "view"
    is_favorite = pl.col("event_type") == "favorite"
    delta = pl.col("time_delta_us")
    event_time = pl.col("event_time_offset_us")
    interactions = (
        candidate_context.lazy()
        .join(
            events.lazy(),
            on=["user_id", "item_id"],
            how="inner",
        )
        .filter(event_time < pl.col("anchor_view_offset_us"))
        .with_columns(
            (pl.col("anchor_view_offset_us") - event_time).alias("time_delta_us")
        )
        .collect()
    )
    # Контроль отсутствия временной утечки
    assert interactions.filter(delta <= 0).is_empty()
    features = interactions.group_by("request_id", "item_id").agg(
        # Частота просмотров
        (is_view & (delta <= US_PER_HOUR)).sum().alias("n_views_1h"),
        (is_view & (delta <= US_PER_DAY)).sum().alias("n_views_1d"),
        (is_view & (delta <= 3 * US_PER_DAY)).sum().alias("n_views_3d"),
        (is_view & (delta <= 7 * US_PER_DAY)).sum().alias("n_views_7d"),
        is_view.sum().alias("n_views_all"),
        # Избранное
        is_favorite.sum().alias("n_favorites_all"),
        is_favorite.any().cast(pl.Int8).alias("is_favorite"),
        # Давность взаимодействий
        (delta.filter(is_view).min() / US_PER_HOUR)
        .cast(pl.Float32)
        .alias("hours_since_last_view"),
        (delta.filter(is_view).max() / US_PER_HOUR)
        .cast(pl.Float32)
        .alias("hours_since_first_view"),
        (delta.filter(is_favorite).min() / US_PER_HOUR)
        .cast(pl.Float32)
        .alias("hours_since_last_favorite"),
        # Регулярность взаимодействий
        (event_time // US_PER_DAY).n_unique().alias("n_active_days"),
        ((event_time.max() - event_time.min()) / US_PER_HOUR)
        .cast(pl.Float32)
        .alias("interaction_span_hours"),
        is_view.any().cast(pl.Int8).alias("viewed_before"),
    )
    zero_fill_cols = [
        "n_views_1h",
        "n_views_1d",
        "n_views_3d",
        "n_views_7d",
        "n_views_all",
        "n_favorites_all",
        "is_favorite",
        "n_active_days",
        "viewed_before",
    ]
    return (
        candidate_context.select("request_id", "item_id")
        .join(
            features,
            on=["request_id", "item_id"],
            how="left",
            validate="1:1",
        )
        .with_columns(pl.col(zero_fill_cols).fill_null(0))
    )


POPULARITY_WINDOWS = (1, 3, 7)
POPULARITY_LOOKBACK_US = max(POPULARITY_WINDOWS) * US_PER_DAY


def load_popularity_events(history, candidate_items, snapshot_us):
    """Загружает события для расчёта популярности объявлений."""
    return (
        history.filter(
            pl.col("event_time_offset_us").is_between(
                snapshot_us - POPULARITY_LOOKBACK_US,
                snapshot_us,
                closed="left",
            )
        )
        .select(
            "item_id",
            "user_id",
            "event_type",
            "event_time_offset_us",
        )
        .join(
            candidate_items.lazy(),
            on="item_id",
            how="semi",
        )
        .collect()
    )


def compute_popularity_counts(events, candidate_items, snapshot_us):
    """Рассчитывает абсолютные показатели популярности объявлений."""
    is_view = pl.col("event_type") == "view"
    is_favorite = pl.col("event_type") == "favorite"
    is_contact = pl.col("event_type") == "first_text_message"
    aggregations = []
    for days in POPULARITY_WINDOWS:
        in_window = (
            pl.col("event_time_offset_us") >= snapshot_us - days * US_PER_DAY
        ) & (pl.col("event_time_offset_us") < snapshot_us)
        aggregations.extend(
            [
                (is_view & in_window).sum().alias(f"item_views_{days}d"),
                pl.col("user_id")
                .filter(is_view & in_window)
                .n_unique()
                .alias(f"item_unique_viewers_{days}d"),
                (is_favorite & in_window).sum().alias(f"item_favorites_{days}d"),
                (is_contact & in_window).sum().alias(f"item_contacts_{days}d"),
            ]
        )
    counts = events.group_by("item_id").agg(aggregations)
    return candidate_items.join(
        counts,
        on="item_id",
        how="left",
        validate="1:1",
    ).fill_null(0)


SNAPSHOT_INTERVAL_US = US_PER_HOUR


def assign_popularity_snapshot(candidate_context):
    """Определяет последний почасовой срез для каждого запроса."""
    result = candidate_context.with_columns(
        (
            (pl.col("anchor_view_offset_us") // SNAPSHOT_INTERVAL_US)
            * SNAPSHOT_INTERVAL_US
        ).alias("snapshot_us")
    )
    # Проверяем отсутствие будущих срезов
    assert result.filter(
        pl.col("snapshot_us") > pl.col("anchor_view_offset_us")
    ).is_empty()
    # Проверяем актуальность среза
    assert result.filter(
        pl.col("anchor_view_offset_us") - pl.col("snapshot_us") >= SNAPSHOT_INTERVAL_US
    ).is_empty()
    return result


def load_snapshot_events(history, context, lookback_us):
    """Загружает события для расчёта почасовых срезов."""
    earliest_snapshot = context["snapshot_us"].min()
    latest_snapshot = context["snapshot_us"].max()
    start_us = earliest_snapshot - lookback_us
    end_us = latest_snapshot
    events = (
        history.filter(
            pl.col("event_time_offset_us").is_between(
                start_us,
                end_us,
                closed="left",
            )
        )
        .select(
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
        )
        .collect()
    )
    assert events["event_time_offset_us"].min() >= start_us
    assert events["event_time_offset_us"].max() < end_us
    return events


def compute_hourly_event_counts(events):
    """Рассчитывает глобальные количества событий по часам."""
    return (
        events.with_columns(
            ((pl.col("event_time_offset_us") // US_PER_HOUR) * US_PER_HOUR).alias(
                "hour_start_us"
            )
        )
        .group_by("hour_start_us")
        .agg(
            (pl.col("event_type") == "view").sum().alias("n_views"),
            (pl.col("event_type") == "favorite").sum().alias("n_favorites"),
            (pl.col("event_type") == "first_text_message").sum().alias("n_contacts"),
        )
        .sort("hour_start_us")
    )


SMOOTHING_ALPHA = 10.0


def compute_snapshot_priors(hourly_counts, context):
    """Рассчитывает глобальные частоты для каждого временного среза."""
    snapshots = context["snapshot_us"].unique().sort()
    results = []
    for snapshot_us in snapshots:
        row = {"snapshot_us": snapshot_us}
        for days in POPULARITY_WINDOWS:
            start_us = snapshot_us - days * US_PER_DAY
            window = hourly_counts.filter(
                pl.col("hour_start_us").is_between(
                    start_us,
                    snapshot_us,
                    closed="left",
                )
            )
            # Используем только завершившиеся часы
            assert window["hour_start_us"].max() + US_PER_HOUR <= snapshot_us
            views = window["n_views"].sum()
            favorites = window["n_favorites"].sum()
            contacts = window["n_contacts"].sum()
            assert views > 0
            row[f"global_contact_rate_{days}d"] = contacts / views
            row[f"global_favorite_rate_{days}d"] = favorites / views
        results.append(row)
    return pl.DataFrame(results)


def compute_snapshot_popularity(
    events,
    candidate_items,
    snapshot_us,
    priors,
    alpha=SMOOTHING_ALPHA,
):
    """Рассчитывает признаки популярности для одного временного среза."""
    snapshot_events = events.filter(
        pl.col("event_time_offset_us").is_between(
            snapshot_us - POPULARITY_LOOKBACK_US,
            snapshot_us,
            closed="left",
        )
    ).join(
        candidate_items,
        on="item_id",
        how="semi",
    )
    # Контроль отсутствия временной утечки
    assert snapshot_events.filter(
        pl.col("event_time_offset_us") >= snapshot_us
    ).is_empty()
    # Абсолютные показатели популярности
    counts = compute_popularity_counts(
        events=snapshot_events,
        candidate_items=candidate_items,
        snapshot_us=snapshot_us,
    )
    # Глобальные частоты соответствующего среза
    prior = priors.filter(pl.col("snapshot_us") == snapshot_us).row(0, named=True)
    rate_features = []
    for days in POPULARITY_WINDOWS:
        views = pl.col(f"item_views_{days}d")
        contacts = pl.col(f"item_contacts_{days}d")
        favorites = pl.col(f"item_favorites_{days}d")
        rate_features.extend(
            [
                (
                    (contacts + alpha * prior[f"global_contact_rate_{days}d"])
                    / (views + alpha)
                )
                .cast(pl.Float32)
                .alias(f"item_contact_rate_{days}d"),
                (
                    (favorites + alpha * prior[f"global_favorite_rate_{days}d"])
                    / (views + alpha)
                )
                .cast(pl.Float32)
                .alias(f"item_favorite_rate_{days}d"),
            ]
        )
    return counts.with_columns(
        *rate_features,
        pl.lit(snapshot_us, dtype=pl.Int64).alias("snapshot_us"),
    )


def build_popularity_features(events, context, priors):
    """Формирует таблицу почасовых признаков популярности."""
    snapshots = context["snapshot_us"].unique().sort()
    results = []
    for snapshot_us in tqdm(
        snapshots,
        desc="Расчёт популярности",
    ):
        candidate_items = (
            context.filter(pl.col("snapshot_us") == snapshot_us)
            .select("item_id")
            .unique()
        )
        features = compute_snapshot_popularity(
            events=events,
            candidate_items=candidate_items,
            snapshot_us=snapshot_us,
            priors=priors,
        )
        results.append(features)
    return pl.concat(results)


def load_item_audiences(history, items, snapshot_us):
    """Собирает уникальные взаимодействия покупателей с объявлениями."""
    audiences = (
        history.filter(pl.col("event_time_offset_us") < snapshot_us)
        .join(
            items.lazy(),
            on="item_id",
            how="semi",
        )
        .select(
            "user_id",
            "item_id",
            "event_type",
        )
        .unique()
        .collect()
    )
    return audiences


def build_audience_matrix(audiences, event_type, item_ids, user_ids):
    """Строит бинарную CSR-матрицу для заданного типа события."""
    events = audiences.filter(pl.col("event_type") == event_type)
    rows = np.searchsorted(
        item_ids,
        events["item_id"].to_numpy(),
    ).astype(np.int32)
    cols = np.searchsorted(
        user_ids,
        events["user_id"].to_numpy(),
    ).astype(np.int32)
    matrix = sp.csr_matrix(
        (
            np.ones(len(rows), dtype=np.uint8),
            (rows, cols),
        ),
        shape=(len(item_ids), len(user_ids)),
    )
    matrix.sort_indices()
    assert matrix.nnz == events.height
    assert matrix.has_sorted_indices
    return matrix


@njit(parallel=True)
def compute_audience_intersections(
    indptr,
    indices,
    anchor_indices,
    candidate_indices,
):
    """Вычисляет размеры пересечений аудиторий методом двух указателей."""
    n_pairs = len(anchor_indices)
    intersections = np.zeros(n_pairs, dtype=np.int32)
    for i in prange(n_pairs):
        anchor = anchor_indices[i]
        candidate = candidate_indices[i]
        left = indptr[anchor]
        left_end = indptr[anchor + 1]
        right = indptr[candidate]
        right_end = indptr[candidate + 1]
        count = 0
        while left < left_end and right < right_end:
            user_a = indices[left]
            user_b = indices[right]
            if user_a == user_b:
                count += 1
                left += 1
                right += 1
            elif user_a < user_b:
                left += 1
            else:
                right += 1
        intersections[i] = count
    return intersections


AUDIENCE_FEATURE_NAMES = {
    "view": "n_common_viewers",
    "favorite": "n_common_favorites",
    "first_text_message": "n_common_contacts",
}


def count_unique_viewers(history, snapshot_us):
    """Подсчитывает уникальных зрителей до временного среза."""
    return (
        history.filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") < snapshot_us)
        )
        .select(pl.col("user_id").n_unique())
        .collect()
        .item()
    )


def compute_audience_similarity(
    pair_features,
    view_matrix,
    anchor_indices,
    candidate_indices,
    total_viewers,
):
    """Рассчитывает нормализованные показатели сходства аудиторий."""
    sizes = np.diff(view_matrix.indptr)
    a = sizes[anchor_indices].astype(np.float64)
    b = sizes[candidate_indices].astype(np.float64)
    common = pair_features["n_common_viewers"].to_numpy().astype(np.float64)

    def safe_divide(numerator, denominator):
        """Выполняет деление с обработкой нулевого знаменателя."""
        return np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 0,
        ).astype(np.float32)

    jaccard = safe_divide(
        common,
        a + b - common,
    )
    cosine = safe_divide(
        common,
        np.sqrt(a * b),
    )
    lift = safe_divide(
        common * total_viewers,
        a * b,
    )
    conditional_prob = safe_divide(
        common,
        a,
    )
    return pair_features.with_columns(
        pl.Series("anchor_audience_size", a.astype(np.int32)),
        pl.Series("item_audience_size", b.astype(np.int32)),
        pl.Series("view_jaccard", jaccard),
        pl.Series("view_cosine", cosine),
        pl.Series("view_lift", lift),
        pl.Series("view_conditional_prob", conditional_prob),
    )


def load_user_events(history, queries):
    """Загружает историю покупателей до последнего запроса."""
    users = queries.select("user_id").unique()
    max_query_time = queries["anchor_view_offset_us"].max()
    return (
        history.filter(pl.col("event_time_offset_us") < max_query_time)
        .join(
            users.lazy(),
            on="user_id",
            how="semi",
        )
        .select(
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
            "microcat_id",
            "location_id",
            "region_id",
        )
        .collect()
    )


def build_user_timeline(events):
    """Формирует хронологическую последовательность событий покупателей."""
    return (
        events.sort(["user_id", "event_time_offset_us"])
        .with_columns(
            (pl.col("event_type") == "view").cast(pl.UInt32).alias("is_view"),
            (pl.col("event_type") == "favorite").cast(pl.UInt32).alias("is_favorite"),
            (pl.col("event_type") == "first_text_message")
            .cast(pl.UInt32)
            .alias("is_contact"),
            (pl.col("event_time_offset_us") // US_PER_DAY).alias("event_day"),
        )
        .with_columns(
            pl.col("is_view").cum_sum().over("user_id").alias("user_views_all"),
            pl.col("is_favorite").cum_sum().over("user_id").alias("user_favorites_all"),
            pl.col("is_contact").cum_sum().over("user_id").alias("user_contacts_all"),
            pl.col("event_time_offset_us")
            .cum_min()
            .over("user_id")
            .alias("first_event_us"),
            pl.struct("user_id", "event_day")
            .is_first_distinct()
            .cast(pl.UInt32)
            .cum_sum()
            .over("user_id")
            .alias("user_active_days"),
        )
    )


def add_user_diversity_features(timeline):
    """Добавляет накопительные признаки разнообразия интересов."""
    feature_mapping = {
        "item_id": "user_unique_items",
        "microcat_id": "user_unique_microcats",
        "location_id": "user_unique_locations",
    }
    expressions = []
    for column, feature_name in feature_mapping.items():
        expressions.append(
            (
                (pl.col("is_view") == 1)
                & pl.col(column).is_not_null()
                & pl.struct("user_id", "is_view", column).is_first_distinct()
            )
            .cast(pl.UInt32)
            .cum_sum()
            .over("user_id")
            .alias(feature_name)
        )
    return timeline.with_columns(expressions)


USER_COUNTER_COLS = [
    "user_views_all",
    "user_favorites_all",
    "user_contacts_all",
    "user_active_days",
    "user_unique_items",
    "user_unique_microcats",
    "user_unique_locations",
]


def get_user_snapshot(queries, timeline):
    """Получает состояние покупателя строго до момента запроса."""
    timeline_snapshot = (
        timeline.select(
            "user_id",
            "event_time_offset_us",
            "first_event_us",
            *USER_COUNTER_COLS,
        )
        .unique(
            subset=["user_id", "event_time_offset_us"],
            keep="last",
        )
        .sort("event_time_offset_us")
    )
    result = (
        queries.select(
            "request_id",
            "user_id",
            "anchor_view_offset_us",
        )
        .sort("anchor_view_offset_us")
        .join_asof(
            timeline_snapshot,
            left_on="anchor_view_offset_us",
            right_on="event_time_offset_us",
            by="user_id",
            strategy="backward",
            allow_exact_matches=False,
        )
    )
    # Проверяем отсутствие временной утечки
    assert result.filter(
        pl.col("event_time_offset_us") >= pl.col("anchor_view_offset_us")
    ).is_empty()
    assert result.height == queries.height
    return result.with_columns(
        pl.col(USER_COUNTER_COLS).fill_null(0),
        (
            (pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us"))
            / US_PER_HOUR
        )
        .cast(pl.Float32)
        .alias("user_hours_since_last_event"),
        ((pl.col("anchor_view_offset_us") - pl.col("first_event_us")) / US_PER_HOUR)
        .cast(pl.Float32)
        .alias("user_hours_since_first_event"),
    )


USER_ACTIVITY_WINDOWS = {
    "1h": US_PER_HOUR,
    "1d": US_PER_DAY,
    "7d": 7 * US_PER_DAY,
}


def add_user_activity_features(user_features, timeline):
    """Рассчитывает активность покупателя в скользящих окнах."""
    cumulative_views = (
        timeline.select(
            "user_id",
            "event_time_offset_us",
            "user_views_all",
        )
        .unique(
            subset=["user_id", "event_time_offset_us"],
            keep="last",
        )
        .rename(
            {
                "event_time_offset_us": "previous_event_us",
                "user_views_all": "previous_views",
            }
        )
        .sort("previous_event_us")
    )
    result = user_features.sort("anchor_view_offset_us")
    for window_name, window_us in USER_ACTIVITY_WINDOWS.items():
        result = result.with_columns(
            (pl.col("anchor_view_offset_us") - window_us).alias("window_start_us")
        ).join_asof(
            cumulative_views,
            left_on="window_start_us",
            right_on="previous_event_us",
            by="user_id",
            strategy="backward",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        # Проверяем временную границу
        assert result.filter(
            pl.col("previous_event_us") >= pl.col("window_start_us")
        ).is_empty()
        # Проверяем корректность накопительных счётчиков
        assert result.filter(
            pl.col("previous_views") > pl.col("user_views_all")
        ).is_empty()
        result = result.with_columns(
            (pl.col("user_views_all") - pl.col("previous_views").fill_null(0)).alias(
                f"user_views_{window_name}"
            )
        ).drop(
            "window_start_us",
            "previous_event_us",
            "previous_views",
        )
    return result


def safe_ratio(numerator, denominator):
    """Вычисляет отношение с обработкой нулевого знаменателя."""
    return (
        pl.when(denominator > 0)
        .then(numerator / denominator)
        .otherwise(None)
        .cast(pl.Float32)
    )


def add_user_ratio_features(features):
    """Рассчитывает относительные характеристики покупателя."""
    return features.with_columns(
        safe_ratio(
            pl.col("user_contacts_all"),
            pl.col("user_views_all"),
        ).alias("user_contact_rate"),
        safe_ratio(
            pl.col("user_favorites_all"),
            pl.col("user_views_all"),
        ).alias("user_favorite_rate"),
        safe_ratio(
            pl.col("user_unique_items"),
            pl.col("user_views_all"),
        ).alias("user_unique_items_share"),
        safe_ratio(
            pl.col("user_views_all"),
            pl.col("user_active_days"),
        ).alias("user_views_per_active_day"),
        safe_ratio(
            pl.col("user_views_1h"),
            pl.col("user_views_1d"),
        ).alias("user_views_1h_share"),
        safe_ratio(
            pl.col("user_views_1d"),
            pl.col("user_views_7d"),
        ).alias("user_views_1d_share"),
    )


SESSION_GAP_US = 30 * 60 * 1_000_000


def assign_user_sessions(timeline, session_gap_us):
    """Разбивает хронологическую историю покупателей на сессии."""
    return timeline.with_columns(
        pl.col("event_time_offset_us").diff().over("user_id").alias("event_gap_us")
    ).with_columns(
        (pl.col("event_gap_us").is_null() | (pl.col("event_gap_us") >= session_gap_us))
        .cast(pl.UInt32)
        .cum_sum()
        .over("user_id")
        .alias("session_id")
    )


SESSION_KEYS = ["user_id", "session_id"]
SESSION_COUNTER_COLS = [
    "session_views",
    "session_favorites",
    "session_contacts",
    "session_unique_items",
    "session_unique_microcats",
    "session_unique_locations",
]


def compute_session_timeline(timeline):
    """Рассчитывает накопительные статистики внутри сессий."""
    diversity_mapping = {
        "item_id": "session_unique_items",
        "microcat_id": "session_unique_microcats",
        "location_id": "session_unique_locations",
    }
    diversity_exprs = []
    for column, feature_name in diversity_mapping.items():
        diversity_exprs.append(
            (
                (pl.col("is_view") == 1)
                & pl.col(column).is_not_null()
                & pl.struct(*SESSION_KEYS, "is_view", column).is_first_distinct()
            )
            .cast(pl.UInt32)
            .cum_sum()
            .over(SESSION_KEYS)
            .alias(feature_name)
        )
    return timeline.with_columns(
        pl.col("is_view").cum_sum().over(SESSION_KEYS).alias("session_views"),
        pl.col("is_favorite").cum_sum().over(SESSION_KEYS).alias("session_favorites"),
        pl.col("is_contact").cum_sum().over(SESSION_KEYS).alias("session_contacts"),
        pl.col("event_time_offset_us")
        .cum_min()
        .over(SESSION_KEYS)
        .alias("session_start_us"),
        *diversity_exprs,
    ).select(
        "user_id",
        "event_time_offset_us",
        "session_start_us",
        *SESSION_COUNTER_COLS,
    )


def get_session_features(user_features, session_stats, session_gap_us):
    """Получает состояние текущей сессии строго до запроса."""
    snapshots = session_stats.unique(
        subset=["user_id", "event_time_offset_us"],
        keep="last",
    )
    result = user_features.join(
        snapshots,
        on=["user_id", "event_time_offset_us"],
        how="left",
        validate="m:1",
    ).with_columns(
        (
            pl.col("event_time_offset_us").is_null()
            | (
                pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us")
                >= session_gap_us
            )
        )
        .cast(pl.Int8)
        .alias("is_new_session")
    )
    # Проверяем отсутствие временной утечки
    assert result.filter(
        pl.col("event_time_offset_us") >= pl.col("anchor_view_offset_us")
    ).is_empty()
    # Проверяем наличие статистик для существующих сессий
    assert result.filter(
        (pl.col("is_new_session") == 0) & pl.col("session_start_us").is_null()
    ).is_empty()
    return result.with_columns(
        *[
            pl.when(pl.col("is_new_session") == 1)
            .then(0)
            .otherwise(pl.col(column))
            .cast(pl.UInt32)
            .alias(column)
            for column in SESSION_COUNTER_COLS
        ],
        pl.when(pl.col("is_new_session") == 1)
        .then(0.0)
        .otherwise(
            (pl.col("anchor_view_offset_us") - pl.col("session_start_us")) / 60_000_000
        )
        .cast(pl.Float32)
        .alias("session_duration_minutes"),
    ).drop("session_start_us")


USER_FEATURE_COLS = [
    *USER_COUNTER_COLS,
    "user_hours_since_last_event",
    "user_hours_since_first_event",
    "user_views_1h",
    "user_views_1d",
    "user_views_7d",
    "user_contact_rate",
    "user_favorite_rate",
    "user_unique_items_share",
    "user_views_per_active_day",
    "user_views_1h_share",
    "user_views_1d_share",
    *SESSION_COUNTER_COLS,
    "session_duration_minutes",
    "is_new_session",
]
LOCATION_KEYS = ["user_id", "location_id"]
LOCATION_COUNTER_COLS = [
    "user_location_views",
    "user_location_favorites",
    "user_location_contacts",
]


def build_location_timeline(timeline):
    """Рассчитывает накопительные статистики по локациям."""
    return (
        timeline.drop_nulls("location_id")
        .select(
            "user_id",
            "location_id",
            "event_time_offset_us",
            "is_view",
            "is_favorite",
            "is_contact",
        )
        .sort(["user_id", "location_id", "event_time_offset_us"])
        .with_columns(
            pl.col("is_view")
            .cum_sum()
            .over(LOCATION_KEYS)
            .alias("user_location_views"),
            pl.col("is_favorite")
            .cum_sum()
            .over(LOCATION_KEYS)
            .alias("user_location_favorites"),
            pl.col("is_contact")
            .cum_sum()
            .over(LOCATION_KEYS)
            .alias("user_location_contacts"),
            pl.when(pl.col("is_view") == 1)
            .then(pl.col("event_time_offset_us"))
            .otherwise(None)
            .forward_fill()
            .over(LOCATION_KEYS)
            .alias("last_location_view_us"),
        )
        .unique(
            subset=[*LOCATION_KEYS, "event_time_offset_us"],
            keep="last",
        )
        .select(
            *LOCATION_KEYS,
            "event_time_offset_us",
            "last_location_view_us",
            *LOCATION_COUNTER_COLS,
        )
        .sort("event_time_offset_us")
    )


def compute_location_features(context, timeline, user_features):
    """Рассчитывает географические предпочтения на момент запроса."""
    result = (
        context.sort("anchor_view_offset_us")
        .join_asof(
            timeline,
            left_on="anchor_view_offset_us",
            right_on="event_time_offset_us",
            by=LOCATION_KEYS,
            strategy="backward",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .join(
            user_features.select(
                "request_id",
                "user_views_all",
                "user_favorites_all",
                "user_contacts_all",
            ),
            on="request_id",
            how="left",
            validate="m:1",
        )
        .with_columns(pl.col(LOCATION_COUNTER_COLS).fill_null(0))
    )
    # Контроль временных утечек
    assert result.filter(
        (pl.col("event_time_offset_us") >= pl.col("anchor_view_offset_us"))
        | (pl.col("last_location_view_us") >= pl.col("anchor_view_offset_us"))
    ).is_empty()
    # Локальная активность не может превышать общую
    assert result.filter(
        (pl.col("user_location_views") > pl.col("user_views_all"))
        | (pl.col("user_location_favorites") > pl.col("user_favorites_all"))
        | (pl.col("user_location_contacts") > pl.col("user_contacts_all"))
    ).is_empty()
    return result.select(
        "request_id",
        "location_id",
        *LOCATION_COUNTER_COLS,
        safe_ratio(
            pl.col("user_location_views"),
            pl.col("user_views_all"),
        ).alias("user_location_view_share"),
        safe_ratio(
            pl.col("user_location_favorites"),
            pl.col("user_favorites_all"),
        ).alias("user_location_favorite_share"),
        safe_ratio(
            pl.col("user_location_contacts"),
            pl.col("user_contacts_all"),
        ).alias("user_location_contact_share"),
        (
            (pl.col("anchor_view_offset_us") - pl.col("last_location_view_us"))
            / US_PER_HOUR
        )
        .cast(pl.Float32)
        .alias("user_location_hours_since_view"),
    )


def join_feature_block(base, features, keys, block_name):
    """Присоединяет блок признаков с проверкой корректности."""
    n_rows_before = base.height
    feature_cols = [column for column in features.columns if column not in keys]
    # Проверяем отсутствие дублирующихся названий признаков
    overlap = set(feature_cols) & set(base.columns)
    assert not overlap, f"{block_name}: пересечение признаков {overlap}"
    result = base.join(
        features.with_columns(pl.lit(True).alias("_matched")),
        on=keys,
        how="left",
        validate="m:1",
    )
    assert result.height == n_rows_before, f"{block_name}: изменилось количество строк"
    n_missing = result["_matched"].null_count()
    assert n_missing == 0, f"{block_name}: отсутствуют {n_missing:,} соответствий"
    result = result.drop("_matched")
    print(
        f"{block_name:<25} | "
        f"+{len(feature_cols):2d} признаков | "
        f"{result.estimated_size('mb'):7.1f} МиБ"
    )
    return result


ID_COLS = [
    "request_id",
    "user_id",
    "anchor_item_id",
    "item_id",
    "location_id",
]
TIME_COLS = [
    "anchor_view_offset_us",
    "snapshot_us",
]
TARGET_COL = "target"
GROUP_COL = "request_id"
SERVICE_COLS = ID_COLS + TIME_COLS + [TARGET_COL]


def build_als_matrix(history, train_end_us):
    """Строит бинарную CSR-матрицу взаимодействий до заданного среза."""
    print("Собираем взаимодействия", flush=True)
    pairs = (
        history.filter(pl.col("event_time_offset_us") < train_end_us)
        .select("user_id", "item_id")
        .unique()
        .collect()
    )
    print(f"Уникальных пар: {pairs.height:,}", flush=True)
    user_ids, user_indices = np.unique(
        pairs["user_id"].to_numpy(),
        return_inverse=True,
    )
    item_ids, item_indices = np.unique(
        pairs["item_id"].to_numpy(),
        return_inverse=True,
    )
    print("Строим CSR-матрицу", flush=True)
    matrix = sp.csr_matrix(
        (
            np.ones(pairs.height, dtype=np.float32),
            (
                user_indices.astype(np.int32),
                item_indices.astype(np.int32),
            ),
        ),
        shape=(len(user_ids), len(item_ids)),
    )
    assert matrix.nnz == pairs.height
    return matrix, user_ids, item_ids


def build_als_candidates(queries, neighbors, contacts):
    """Формирует персонализированные списки кандидатов iALS."""
    return (
        queries.select(
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
        )
        .lazy()
        .join(
            neighbors.lazy(),
            on="anchor_item_id",
            how="inner",
        )
        .with_columns(
            pl.int_ranges(0, pl.col("candidate_ids").list.len()).alias("position")
        )
        .explode("candidate_ids", "position")
        .rename({"candidate_ids": "item_id"})
        .drop_nulls("item_id")
        .join(
            contacts.lazy(),
            on=["user_id", "item_id"],
            how="left",
        )
        .filter(
            pl.col("first_contact_us").is_null()
            | (pl.col("first_contact_us") >= pl.col("anchor_view_offset_us"))
        )
        .sort("request_id", "position")
        .with_columns(
            pl.col("item_id").cum_count().over("request_id").alias("als_rank")
        )
        .filter(pl.col("als_rank") <= CANDIDATE_LIMIT)
        .select(
            "request_id",
            "item_id",
            "als_rank",
            pl.lit(1, dtype=pl.Int8).alias("from_als"),
        )
        .collect()
    )


def build_history_candidates(queries, events, contacts, catalog):
    """Формирует кандидатов из личной истории покупателя."""
    earliest_query = queries["anchor_view_offset_us"].min()
    interactions = (
        events.lazy()
        .filter(
            pl.col("event_type").is_in(["view", "favorite"])
            & (pl.col("event_time_offset_us") >= earliest_query - HISTORY_LOOKBACK_US)
        )
        .select(
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
        )
        .join(
            catalog.select("item_id", *GROUP_COLS),
            on="item_id",
            how="inner",
        )
        .drop_nulls(GROUP_COLS)
    )
    return (
        queries.lazy()
        .select(
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
            *GROUP_COLS,
        )
        .join(
            interactions,
            on=["user_id", *GROUP_COLS],
            how="inner",
        )
        .filter(
            (pl.col("item_id") != pl.col("anchor_item_id"))
            & (pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
            & (
                pl.col("event_time_offset_us")
                >= pl.col("anchor_view_offset_us") - HISTORY_LOOKBACK_US
            )
        )
        .join(
            contacts.lazy(),
            on=["user_id", "item_id"],
            how="left",
        )
        .filter(
            pl.col("first_contact_us").is_null()
            | (pl.col("first_contact_us") >= pl.col("anchor_view_offset_us"))
        )
        .group_by("request_id", "item_id")
        .agg(
            (pl.col("event_type") == "favorite")
            .any()
            .cast(pl.Int8)
            .alias("is_favorite"),
            pl.col("event_time_offset_us").max().alias("last_event_us"),
        )
        .sort(
            ["request_id", "is_favorite", "last_event_us", "item_id"],
            descending=[False, True, True, False],
        )
        .with_columns(
            pl.col("item_id").cum_count().over("request_id").alias("history_rank")
        )
        .filter(pl.col("history_rank") <= CANDIDATE_LIMIT)
        .select(
            "request_id",
            "item_id",
            "history_rank",
            pl.lit(1, dtype=pl.Int8).alias("from_history"),
        )
        .collect()
    )


def merge_candidates(history_candidates, als_candidates):
    """Объединяет кандидатов двух источников и сохраняет их ранги."""
    return (
        history_candidates.join(
            als_candidates,
            on=["request_id", "item_id"],
            how="full",
            coalesce=True,
            validate="1:1",
        )
        .with_columns(
            pl.col("from_history").fill_null(0),
            pl.col("from_als").fill_null(0),
        )
        .with_columns((pl.col("from_history") + pl.col("from_als")).alias("n_sources"))
        .sort("request_id", "item_id")
    )


TEST_START_US = -6 * US_PER_HOUR


def generate(history, catalog, test_ranking_queries):
    test_als_matrix, test_als_user_ids, test_als_item_ids = build_als_matrix(
        history=history,
        train_end_us=TEST_START_US,
    )
    gc.collect()
    print(f"Конец истории: {TEST_START_US / US_PER_HOUR:.0f} ч")
    print(f"Размер матрицы: {test_als_matrix.shape}")
    print(f"Ненулевых элементов: {test_als_matrix.nnz:,}")
    print(
        f"Память процесса: " f"{psutil.Process().memory_info().rss / 1024**3:.2f} ГиБ"
    )
    from implicit.cpu.als import AlternatingLeastSquares

    test_als_model = AlternatingLeastSquares(
        factors=ALS_FACTORS,
        regularization=ALS_REGULARIZATION,
        alpha=ALS_ALPHA,
        iterations=ALS_ITERATIONS,
        random_state=SEED,
        num_threads=os.cpu_count() or 1,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        test_als_model.fit(
            test_als_matrix,
            show_progress=True,
        )
    print(f"Векторы покупателей: " f"{test_als_model.user_factors.shape}")
    print(f"Векторы объявлений: " f"{test_als_model.item_factors.shape}")
    print(
        f"Память процесса: " f"{psutil.Process().memory_info().rss / 1024**3:.2f} ГиБ"
    )
    test_als_item_index = pl.DataFrame(
        {
            "item_id": test_als_item_ids,
            "item_idx": np.arange(len(test_als_item_ids), dtype=np.int32),
        }
    )
    test_groups = test_ranking_queries.select(GROUP_COLS).unique()
    test_als_catalog = (
        catalog.select("item_id", *GROUP_COLS)
        .join(
            test_groups.lazy(),
            on=GROUP_COLS,
            how="semi",
        )
        .join(
            test_als_item_index.lazy(),
            on="item_id",
            how="inner",
        )
        .collect()
    )
    test_als_anchors = (
        test_ranking_queries.select("anchor_item_id", *GROUP_COLS)
        .unique()
        .join(
            test_als_item_index.rename(
                {
                    "item_id": "anchor_item_id",
                    "item_idx": "anchor_idx",
                }
            ),
            on="anchor_item_id",
            how="inner",
        )
    )
    test_als_search_groups = (
        test_als_catalog.group_by(GROUP_COLS)
        .agg(
            pl.col("item_id").alias("item_ids"),
            pl.col("item_idx").alias("item_indices"),
        )
        .join(
            test_als_anchors.group_by(GROUP_COLS).agg(
                pl.col("anchor_item_id").alias("anchor_ids"),
                pl.col("anchor_idx").alias("anchor_indices"),
            ),
            on=GROUP_COLS,
            how="inner",
        )
    )
    test_als_neighbors = search_als_neighbors(
        groups=test_als_search_groups,
        item_factors=test_als_model.item_factors,
        top_k=ALS_POOL_SIZE,
        batch_size=ALS_SEARCH_BATCH_SIZE,
    )
    test_user_events = load_user_events(
        history=history,
        queries=test_ranking_queries,
    )
    test_contacts = (
        test_user_events.filter(pl.col("event_type") == "first_text_message")
        .group_by("user_id", "item_id")
        .agg(pl.col("event_time_offset_us").min().alias("first_contact_us"))
    )
    print(f"Количество контактов: {test_contacts.height:,}")
    print(f"Память: {test_user_events.estimated_size('mb'):.1f} МиБ")
    test_als_candidates = build_als_candidates(
        queries=test_ranking_queries,
        neighbors=test_als_neighbors,
        contacts=test_contacts,
    )
    test_history_candidates = build_history_candidates(
        queries=test_ranking_queries,
        events=test_user_events,
        contacts=test_contacts,
        catalog=catalog,
    )
    test_candidates = merge_candidates(
        test_history_candidates,
        test_als_candidates,
    )
    test_als_features = compute_als_features(
        candidates=test_candidates,
        queries=test_ranking_queries,
        model=test_als_model,
        user_ids=test_als_user_ids,
        item_ids=test_als_item_ids,
    )
    assert test_als_features.height == test_candidates.height
    print(f"Количество строк: {test_als_features.height:,}")
    print(f"Количество признаков: {test_als_features.width - 2}")
    print(f"Память: {test_als_features.estimated_size('mb'):.1f} МиБ")
    return test_candidates, test_als_features, test_user_events


def make_features(
    history,
    catalog,
    test_ranking_queries,
    test_candidates,
    test_als_features,
    test_user_events,
):
    test_candidate_context = test_candidates.select("request_id", "item_id").join(
        test_ranking_queries.select(
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
        ),
        on="request_id",
        how="left",
        validate="m:1",
    )
    test_popularity_context = assign_popularity_snapshot(test_candidate_context)
    assert test_candidate_context.filter(
        pl.col("anchor_item_id") == pl.col("item_id")
    ).is_empty()
    test_user_item_events = (
        test_user_events.filter(pl.col("event_type").is_in(["view", "favorite"]))
        .select(
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
        )
        .join(
            test_candidate_context.select("user_id", "item_id").unique(),
            on=["user_id", "item_id"],
            how="semi",
        )
    )
    test_user_item_features = compute_user_item_features(
        candidate_context=test_candidate_context,
        events=test_user_item_events,
    )
    assert test_user_item_features.height == test_candidates.height
    print(f"Количество строк: {test_user_item_features.height:,}")
    print(f"Количество признаков: {test_user_item_features.width - 2}")
    print(f"Память: {test_user_item_features.estimated_size('mb'):.1f} МиБ")
    del test_user_item_events
    gc.collect()
    print("Формируем историю пользователей", flush=True)
    test_user_timeline = build_user_timeline(test_user_events)
    test_user_timeline = add_user_diversity_features(test_user_timeline)
    print("Рассчитываем пользовательские признаки", flush=True)
    test_user_features = get_user_snapshot(
        queries=test_ranking_queries,
        timeline=test_user_timeline,
    )
    test_user_features = add_user_activity_features(
        user_features=test_user_features,
        timeline=test_user_timeline,
    )
    test_user_features = add_user_ratio_features(test_user_features)
    print("Рассчитываем сессионные признаки", flush=True)
    test_session_timeline = assign_user_sessions(
        timeline=test_user_timeline,
        session_gap_us=SESSION_GAP_US,
    )
    test_session_stats = compute_session_timeline(test_session_timeline)
    test_user_session_features = get_session_features(
        user_features=test_user_features,
        session_stats=test_session_stats,
        session_gap_us=SESSION_GAP_US,
    )
    test_user_features_final = test_user_session_features.select(
        "request_id",
        *USER_FEATURE_COLS,
    )
    assert test_user_features_final.height == test_ranking_queries.height
    assert (
        test_user_features_final["request_id"].n_unique() == test_ranking_queries.height
    )
    print(f"Количество строк: {test_user_features_final.height:,}")
    print(f"Количество признаков: {test_user_features_final.width - 1}")
    del test_session_timeline
    del test_session_stats
    del test_user_session_features
    gc.collect()
    test_item_pairs = test_candidate_context.select(
        "anchor_item_id", "item_id"
    ).unique()
    test_interaction_items = pl.concat(
        [
            test_item_pairs.select(pl.col("anchor_item_id").alias("item_id")),
            test_item_pairs.select("item_id"),
        ]
    ).unique()
    test_item_locations = (
        catalog.select("item_id", "location_id")
        .join(
            test_interaction_items.lazy(),
            on="item_id",
            how="semi",
        )
        .collect()
    )
    assert test_item_locations.height == test_interaction_items.height
    print(f"Уникальных пар: {test_item_pairs.height:,}")
    print(f"Уникальных объявлений: {test_interaction_items.height:,}")
    test_location_context = (
        test_candidate_context.join(
            test_item_locations,
            on="item_id",
            how="left",
            validate="m:1",
        )
        .select(
            "request_id",
            "user_id",
            "anchor_view_offset_us",
            "location_id",
        )
        .unique()
    )
    assert test_location_context["location_id"].null_count() == 0
    test_location_timeline = build_location_timeline(test_user_timeline)
    test_location_features = compute_location_features(
        context=test_location_context,
        timeline=test_location_timeline,
        user_features=test_user_features_final,
    )
    assert test_location_features.height == test_location_context.height
    print(f"Количество строк: {test_location_features.height:,}")
    print(f"Количество признаков: {test_location_features.width - 2}")
    print(f"Память: {test_location_features.estimated_size('mb'):.1f} МиБ")
    del test_location_timeline
    del test_location_context
    del test_user_timeline
    gc.collect()
    test_snapshot_events = load_snapshot_events(
        history=history,
        context=test_popularity_context,
        lookback_us=POPULARITY_LOOKBACK_US,
    )
    test_hourly_counts = compute_hourly_event_counts(test_snapshot_events)
    test_popularity_priors = compute_snapshot_priors(
        test_hourly_counts,
        test_popularity_context,
    )
    test_popularity_features = build_popularity_features(
        events=test_snapshot_events,
        context=test_popularity_context,
        priors=test_popularity_priors,
    )
    assert (
        test_popularity_features.n_unique(subset=["item_id", "snapshot_us"])
        == test_popularity_features.height
    )
    print(f"Количество строк: {test_popularity_features.height:,}")
    print(f"Количество признаков: {test_popularity_features.width - 2}")
    print(f"Память: {test_popularity_features.estimated_size('mb'):.1f} МиБ")
    del test_snapshot_events
    gc.collect()
    test_item_audiences = load_item_audiences(
        history=history,
        items=test_interaction_items,
        snapshot_us=TEST_START_US,
    )
    test_total_viewers = count_unique_viewers(
        history=history,
        snapshot_us=TEST_START_US,
    )
    print(f"Уникальных зрителей: {test_total_viewers:,}")
    print(f"Память: {test_item_audiences.estimated_size('mb'):.1f} МиБ")
    test_audience_item_ids = np.sort(test_interaction_items["item_id"].to_numpy())
    test_audience_user_ids = np.sort(test_item_audiences["user_id"].unique().to_numpy())
    test_pair_anchor_idx = np.searchsorted(
        test_audience_item_ids,
        test_item_pairs["anchor_item_id"].to_numpy(),
    ).astype(np.int32)
    test_pair_candidate_idx = np.searchsorted(
        test_audience_item_ids,
        test_item_pairs["item_id"].to_numpy(),
    ).astype(np.int32)
    assert np.array_equal(
        test_audience_item_ids[test_pair_anchor_idx],
        test_item_pairs["anchor_item_id"].to_numpy(),
    )
    assert np.array_equal(
        test_audience_item_ids[test_pair_candidate_idx],
        test_item_pairs["item_id"].to_numpy(),
    )
    test_audience_matrices = {}
    for event_type in tqdm(
        ["view", "favorite", "first_text_message"],
        desc="Построение CSR",
    ):
        test_audience_matrices[event_type] = build_audience_matrix(
            audiences=test_item_audiences,
            event_type=event_type,
            item_ids=test_audience_item_ids,
            user_ids=test_audience_user_ids,
        )
    print(f"Пар объявлений: {test_item_pairs.height:,}")
    print(f"Размер матриц: {test_audience_matrices['view'].shape}")
    test_audience_features = {}
    for event_type, matrix in tqdm(
        test_audience_matrices.items(),
        desc="Пересечение аудиторий",
    ):
        intersections = compute_audience_intersections(
            indptr=matrix.indptr,
            indices=matrix.indices,
            anchor_indices=test_pair_anchor_idx,
            candidate_indices=test_pair_candidate_idx,
        )
        sizes = np.diff(matrix.indptr)
        assert np.all(intersections >= 0)
        assert np.all(
            intersections
            <= np.minimum(
                sizes[test_pair_anchor_idx],
                sizes[test_pair_candidate_idx],
            )
        )
        feature_name = AUDIENCE_FEATURE_NAMES[event_type]
        test_audience_features[feature_name] = intersections
    test_pair_features = test_item_pairs.with_columns(
        [pl.Series(name, values) for name, values in test_audience_features.items()]
    )
    test_pair_features = compute_audience_similarity(
        pair_features=test_pair_features,
        view_matrix=test_audience_matrices["view"],
        anchor_indices=test_pair_anchor_idx,
        candidate_indices=test_pair_candidate_idx,
        total_viewers=test_total_viewers,
    )
    test_pair_features = (
        test_pair_features.join(
            test_item_locations.rename(
                {
                    "item_id": "anchor_item_id",
                    "location_id": "anchor_location_id",
                }
            ),
            on="anchor_item_id",
            how="left",
            validate="m:1",
        )
        .join(
            test_item_locations,
            on="item_id",
            how="left",
            validate="m:1",
        )
        .with_columns(
            (pl.col("anchor_location_id") == pl.col("location_id"))
            .cast(pl.Int8)
            .alias("same_location")
        )
        .drop("anchor_location_id", "location_id")
    )
    assert test_pair_features.height == test_item_pairs.height
    assert test_pair_features["same_location"].null_count() == 0
    print(f"Количество строк: {test_pair_features.height:,}")
    print(f"Количество признаков: {test_pair_features.width - 2}")
    print(f"Память: {test_pair_features.estimated_size('mb'):.1f} МиБ")
    test_base = test_candidates.join(
        test_ranking_queries.select(
            "request_id",
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
        ),
        on="request_id",
        how="left",
        validate="m:1",
    ).join(
        test_item_locations,
        on="item_id",
        how="left",
        validate="m:1",
    )
    test_base = assign_popularity_snapshot(test_base)
    assert test_base.height == test_candidates.height
    assert test_base["location_id"].null_count() == 0
    assert test_base.filter(pl.col("item_id") == pl.col("anchor_item_id")).is_empty()
    assert test_base.filter(
        pl.col("snapshot_us") > pl.col("anchor_view_offset_us")
    ).is_empty()
    test_feature_blocks = [
        (
            "ALS",
            test_als_features,
            ["request_id", "item_id"],
        ),
        (
            "User × Candidate",
            test_user_item_features,
            ["request_id", "item_id"],
        ),
        (
            "Popularity",
            test_popularity_features,
            ["item_id", "snapshot_us"],
        ),
        (
            "Anchor × Candidate",
            test_pair_features,
            ["anchor_item_id", "item_id"],
        ),
        (
            "User & Session",
            test_user_features_final,
            ["request_id"],
        ),
        (
            "User × Location",
            test_location_features,
            ["request_id", "location_id"],
        ),
    ]
    test_dataset = test_base
    for block_name, features, keys in test_feature_blocks:
        test_dataset = join_feature_block(
            base=test_dataset,
            features=features,
            keys=keys,
            block_name=block_name,
        )
    return test_dataset


def finish_answer(q, catalog, history, scored, path):
    """Исключаем контакты из всей выданной истории. Заполняем короткие списки."""
    from collections import defaultdict

    contacts = (
        history.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id", "event_time_offset_us")
        .collect()
    )
    blocked = defaultdict(set)
    for u, i in (
        contacts.join(q.select("user_id").unique(), on="user_id", how="semi")
        .select("user_id", "item_id")
        .iter_rows()
    ):
        blocked[u].add(i)
    ranked = dict(
        scored.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .group_by("request_id")
        .agg("item_id")
        .iter_rows()
    )
    choices = {}
    missing = []
    for r, u, a, g, h in q.select(
        "request_id", "user_id", "anchor_item_id", *GROUP_COLS
    ).iter_rows():
        choices[r] = [i for i in ranked.get(r, []) if i != a and i not in blocked[u]][
            :10
        ]
        if len(choices[r]) < 10:
            missing.append((r, u, a, g, h))
    print("Запросов с дополнением выдачи:", len(missing))
    if missing:
        groups = (
            q.filter(pl.col("request_id").is_in([x[0] for x in missing]))
            .select(GROUP_COLS)
            .unique()
        )
        pop = (
            contacts.filter(
                pl.col("event_time_offset_us").is_between(
                    TEST_START_US - 7 * US_PER_DAY, TEST_START_US, closed="left"
                )
            )
            .group_by("item_id")
            .agg(pl.col("user_id").n_unique().alias("pop"))
        )
        # Такого запаса достаточно даже после исключения всех контактов и anchor.
        limit = 11 + max(len(blocked[u]) for _, u, *_ in missing)
        pools = (
            catalog.select(*GROUP_COLS, "item_id")
            .join(groups.lazy(), on=GROUP_COLS, how="semi")
            .join(pop.lazy(), on="item_id", how="left")
            .with_columns(pl.col("pop").fill_null(0))
            .group_by(GROUP_COLS)
            .agg(
                pl.col("item_id")
                .sort_by(["pop", "item_id"], descending=[True, False])
                .head(limit)
            )
            .collect()
        )
        lookup = {(g, h): ids for g, h, ids in pools.iter_rows()}
        for r, u, a, g, h in missing:
            for i in lookup.get((g, h), []):
                if i != a and i not in blocked[u] and i not in choices[r]:
                    choices[r].append(i)
                if len(choices[r]) == 10:
                    break
    for r, u, a in q.select("request_id", "user_id", "anchor_item_id").iter_rows():
        ids = choices[r]
        assert (
            len(ids) == len(set(ids)) <= 10
            and a not in ids
            and not blocked[u].intersection(ids)
        )
    checked = (
        q.select("request_id", *GROUP_COLS)
        .with_columns(
            pl.Series("item_id", list(choices.values()), dtype=pl.List(pl.Int32))
        )
        .explode("item_id")
        .drop_nulls("item_id")
    )
    assert (
        checked.lazy()
        .join(catalog, on=[*GROUP_COLS, "item_id"], how="anti")
        .collect()
        .is_empty()
    )
    short = [(r, len(ids)) for r, ids in choices.items() if len(ids) < 10]
    print("Запросов с менее чем 10 допустимыми объявлениями:", len(short), short[:10])
    output = pl.DataFrame(
        {
            "request_id": list(choices),
            "item_ids": [" ".join(map(str, x)) for x in choices.values()],
        }
    )
    assert (
        output.height == q.height
        and output["request_id"].to_list() == q["request_id"].to_list()
    )
    tmp = path.with_suffix(".tmp")
    output.write_csv(tmp, quote_style="never")
    assert pl.read_csv(
        tmp,
        schema_overrides={"request_id": pl.String, "item_ids": pl.String},
        missing_utf8_is_empty_string=True,
    ).equals(output)
    tmp.replace(path)
    print(path, output.shape)
    return output


def submit(model, feature_cols, data_dir, work_dir="/kaggle/working"):
    """Строит локальный файл ответа без отправки организаторам."""
    data_dir = Path(data_dir)
    work = Path(work_dir)
    cache = work / "test_als_v1"
    cache.mkdir(parents=True, exist_ok=True)
    assert list(model.feature_names_) == list(feature_cols) and len(feature_cols) == 88
    history = pl.scan_parquet(data_dir / "history.parquet")
    catalog = pl.scan_parquet(data_dir / "catalog.parquet")
    q = pl.read_parquet(data_dir / "requests.parquet").join(
        catalog.select(
            pl.col("item_id").alias("anchor_item_id"), *GROUP_COLS
        ).collect(),
        on="anchor_item_id",
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    assert (
        q.height == q["request_id"].n_unique() == 31038
        and q.drop_nulls().height == q.height
    )
    assert (
        TEST_START_US <= q["anchor_view_offset_us"].min()
        and q["anchor_view_offset_us"].max() < 0
    )
    paths = [
        cache / (name + ".parquet") for name in ("candidates", "features", "events")
    ]
    if not all(p.exists() for p in paths):
        print("Обучение iALS до −6 ч", flush=True)
        parts = generate(history, catalog, q)
        for p, part in zip(paths, parts):
            tmp = p.with_suffix(".tmp")
            part.write_parquet(tmp, compression="zstd")
            tmp.replace(p)
    else:
        print("Загружаем сохранённые результаты iALS")
        parts = [pl.read_parquet(p) for p in paths]
    gc.collect()
    print("Расчёт признаков", flush=True)
    table = make_features(history, catalog, q, *parts)
    assert (
        table.height == parts[0].height
        and table.select("request_id", "item_id").n_unique() == table.height
    )
    assert set(feature_cols) == set(table.columns) - set(SERVICE_COLS)
    del parts
    scores = np.concatenate(
        [
            model.predict(
                batch.select(feature_cols).cast(pl.Float32).to_numpy(order="fortran")
            )
            for batch in table.iter_slices(100000)
        ]
    )
    assert np.isfinite(scores).all()
    scored = table.select("request_id", "item_id").with_columns(
        pl.Series("score", scores)
    )
    scored.write_parquet(cache / "scores.parquet")
    del table
    return finish_answer(q, catalog, history, scored, work / "answer.csv")
