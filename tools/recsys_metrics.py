"""Метрики рекомендаций с бинарной релевантностью."""

from math import log2


def _ratio(a, b):
    return a / b if b else None


def recall_at_k(items, targets, k=100):
    """Доля целей в первых k позициях."""
    if k < 1:
        raise ValueError("k must be positive.")
    targets = set(targets)
    return _ratio(len(targets.intersection(items[:k])), len(targets))


def hit_rate_at_k(items, targets, k=100):
    """Индикатор хотя бы одного попадания для одного запроса."""
    if k < 1:
        raise ValueError("k must be positive.")
    targets = set(targets)
    return int(not targets.isdisjoint(items[:k])) if targets else None


def ndcg_at_k(items, targets, k=10):
    """NDCG для одного запроса с бинарной релевантностью."""
    if k < 1:
        raise ValueError("k must be positive.")
    targets = set(targets)
    if not targets:
        return None
    top = items[:k]
    if len(top) != len(set(top)):
        raise ValueError("Duplicate candidates in top k.")
    dcg = sum(1 / log2(rank + 1) for rank, item in enumerate(top, 1)
              if item in targets)
    idcg = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(targets)) + 1))
    return dcg / idcg


def request_coverage(n_covered, n_requests):
    """Доля запросов, достигших выбранной глубины выдачи."""
    if not 0 <= n_covered <= n_requests:
        raise ValueError("Invalid request counts.")
    return _ratio(n_covered, n_requests)


coverage = request_coverage  # Старое имя для совместимости с V1.


def catalog_coverage(n_unique_items, catalog_size):
    """Доля уникальных рекомендованных объявлений от всего каталога."""
    if not 0 <= n_unique_items <= catalog_size:
        raise ValueError("Invalid catalog counts.")
    return _ratio(n_unique_items, catalog_size)


def evaluate_candidates(request_ids, target_pairs, predictions, *,
                        ndcg_k=10, recall_k=100, catalog_size=None,
                        ranked=True):
    """Оценка на одном срезе. predictions содержит пары (request_id, список ID).

    Пропущенные запросы получают пустую выдачу. Recall, HitRate и NDCG
    усредняются по запросам с целями. Остальные метрики используют все
    переданные запросы. При нулевом знаменателе возвращается None.

    Для полного пула без определённого порядка задайте ranked=False.
    Для Coverage передайте число уникальных ID всего каталога. Предполагается,
    что кандидаты уже проверены на принадлежность каталогу. Coverage@K
    и HitRate@K используют recall_k. Не обрезайте списки заранее, если
    нужны метрики полного пула. Без catalog_size множества ID не хранятся.
    """
    if min(ndcg_k, recall_k) < 1:
        raise ValueError("Cutoffs must be positive.")
    queries = set(request_ids)
    labels = {}
    for query, item in target_pairs:
        if query not in queries:
            raise ValueError(f"Unknown target request: {query}")
        labels.setdefault(query, set()).add(item)

    seen = set()
    all_items, top_items = set(), set()
    ndcg = recall = pool_recall = 0.0
    covered = full = total = hits = pool_hits = 0
    for query, items in predictions:
        if query not in queries or query in seen:
            raise ValueError(f"Unknown or repeated prediction request: {query}")
        seen.add(query)
        unique = set(items)
        if len(items) != len(unique):
            raise ValueError(f"Duplicate candidates for request {query}")
        total += len(items)
        covered += len(items) > 0
        full += len(items) >= ndcg_k
        if catalog_size is not None:
            all_items.update(unique)
            if ranked:
                top_items.update(items[:recall_k])
        if query in labels:
            targets = labels[query]
            found = len(targets & unique)
            pool_recall += found / len(targets)
            pool_hits += found > 0
            if ranked:
                count = len(targets.intersection(items[:recall_k]))
                recall += count / len(targets)
                hits += count > 0
                ndcg += ndcg_at_k(items, targets, ndcg_k)

    n, m = len(queries), len(labels)
    result = {
        "n_requests": n,
        "n_requests_with_targets": m,
        "request_coverage": request_coverage(covered, n),
        f"full_coverage@{ndcg_k}": request_coverage(full, n),
        "mean_candidates": _ratio(total, n),
        "pool_recall": _ratio(pool_recall, m),
        "hit_rate": _ratio(pool_hits, m),
    }
    if ranked:
        result.update({
            f"NDCG@{ndcg_k}": _ratio(ndcg, m),
            f"Recall@{recall_k}": _ratio(recall, m),
            f"HitRate@{recall_k}": _ratio(hits, m),
        })
    if catalog_size is not None:
        result["n_unique_items"] = len(all_items)
        result["Coverage"] = catalog_coverage(len(all_items), catalog_size)
        if ranked:
            result[f"Coverage@{recall_k}"] = catalog_coverage(len(top_items), catalog_size)
    return result
