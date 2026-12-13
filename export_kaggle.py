from io import BytesIO
from zipfile import ZIP_STORED, ZipFile

from IPython.display import FileLink, display


def export():
    """Собираем подготовленные таблицы из финального ноутбука."""
    with ZipFile("/kaggle/working/reproduce.zip", "w", ZIP_STORED, allowZip64=True) as archive:
        def put(frame, name):
            """Записываем таблицу в архив."""
            buffer = BytesIO()
            frame.write_parquet(buffer, compression="zstd")
            archive.writestr(name + ".parquet", buffer.getvalue())

        for filename in ["catboost_final.cbm", "feature_columns.json"]:
            archive.write(OUTPUT_DIR / filename, filename)
        archive.write(RANKING_DIR / "feature_groups.json", "feature_groups.json")
        for name in WINDOWS:
            put(window_queries[name], name + "/queries")
            archive.write(window_dir(name) / "rank_features.parquet", name + "/rank_features.parquet")
            if name.startswith("train"):
                put(train_original[name], name + "/original")
            else:
                archive.write(RANKING_DIR / LEGACY_FILES[name], name + "/original.parquet")
        put(window_targets["validation"], "validation/targets")
        put(first_contacts, "contacts")
        put(catalog_df.select("item_id", *GROUP_COLS), "catalog")
        archive.write("/kaggle/working/answer.csv", "reference.csv")
    display(FileLink("reproduce.zip"))


if __name__ == "__main__":
    export()
