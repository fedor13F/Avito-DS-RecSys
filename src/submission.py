from collections import defaultdict

import polars as pl

GROUP = ["microcat_id", "region_id"]


def fallback(catalog, contacts, missing, limit, config):
    """Подбираем популярные объявления в нужных группах."""
    hour = 3_600_000_000
    end = config["test_start_hour"] * hour
    start = end - config["fallback_days"] * 24 * hour
    popularity = (
        contacts.filter(pl.col("first_contact_us").is_between(start, end, closed="left"))
        .group_by("item_id").len(name="popularity")
    )
    groups = (
        catalog.join(missing.select(GROUP).unique(), on=GROUP, how="semi")
        .join(popularity, on="item_id", how="left")
        .with_columns(pl.col("popularity").fill_null(0))
        .group_by(GROUP)
        .agg(pl.col("item_id").sort_by(["popularity", "item_id"], descending=[True, False]).head(limit))
    )
    return {(g, h): items for g, h, items in groups.iter_rows()}


def submit(root, ranked, config, destination):
    """Исключаем контакты и исходное объявление, проверяем группы и сохраняем CSV."""
    queries = pl.read_parquet(root / "test/queries.parquet")
    contacts = pl.read_parquet(root / "contacts.parquet")
    catalog = pl.read_parquet(root / "catalog.parquet")
    blocked = defaultdict(set)
    for user, item in contacts.join(queries, on="user_id", how="semi").select("user_id", "item_id").iter_rows():
        blocked[user].add(item)
    lists = dict(ranked.group_by("request_id").agg("item_id").iter_rows())
    k = config["top_k"]
    choices = {}
    cols = ["request_id", "user_id", "anchor_item_id", *GROUP]
    for key, user, anchor, g, h in queries.select(cols).iter_rows():
        items = (i for i in lists.get(key, []) if i != anchor and i not in blocked[user])
        choices[key] = list(dict.fromkeys(items))[:k]
    short = [key for key, ids in choices.items() if len(ids) < k]
    if short:
        missing = queries.filter(pl.col("request_id").is_in(short))
        limit = k + 1 + max(len(blocked[u]) for u in missing["user_id"])
        popular = fallback(catalog, contacts, missing, limit, config)
        for key, user, anchor, g, h in missing.select(cols).iter_rows():
            for item in popular.get((g, h), []):
                if item != anchor and item not in blocked[user] and item not in choices[key]:
                    choices[key].append(item)
                if len(choices[key]) == k:
                    break
    if len(choices) != queries.height:
        raise ValueError("Повторяются идентификаторы запросов")
    check = queries.select(GROUP).with_columns(
        pl.Series("item_id", list(choices.values()), dtype=pl.List(pl.Int32))
    ).explode("item_id").drop_nulls("item_id")
    if not check.join(catalog, on=[*GROUP, "item_id"], how="anti").is_empty():
        raise ValueError("Нарушены ограничения категории или региона")
    answer = pl.DataFrame({
        "request_id": list(choices),
        "item_ids": [" ".join(map(str, ids)) for ids in choices.values()],
    })
    print("Запросов", answer.height, "коротких списков", sum(len(x) < k for x in choices.values()))
    answer.write_csv(destination, quote_style="never")
