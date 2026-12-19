import pandas as pd

from aix_page.features.pipeline import assign_partitions, crossfit_features
from aix_page.ingestion.synthetic import make_aggregated_fixture


def test_setting_groups_never_cross_partitions() -> None:
    data = make_aggregated_fixture(2000, 1)
    duplicate = pd.concat([data, data.iloc[:100]], ignore_index=True)
    split = assign_partitions(duplicate)
    assert split.groupby("setting_key").partition.nunique().max() == 1


def test_oof_singleton_does_not_leak_own_target() -> None:
    split = assign_partitions(make_aggregated_fixture(8000, 2))
    featured = crossfit_features(split)
    assert featured.filter(like="hist_").notna().all().all()
    assert all("Click" not in column for column in featured.filter(like="hist_").columns)


def test_changing_own_click_cannot_change_training_features() -> None:
    frame = assign_partitions(make_aggregated_fixture(50, 9))
    frame["partition"] = "model_train"
    frame["AdID"] = range(len(frame))
    frame["AdvertiserID"] = 1
    frame["Click"] = 0
    before = crossfit_features(frame)
    frame.loc[0, "Click"] = 1
    after = crossfit_features(frame)
    pd.testing.assert_series_equal(
        before.filter(like="hist_").iloc[0], after.filter(like="hist_").iloc[0]
    )


def test_sql_smoothing_and_unseen_id_use_out_of_fold_prior() -> None:
    import duckdb

    from scripts.build_kdd_features import create_feature_view

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE qualification_base AS
            SELECT ad_id, oof_fold, data_role, click, 1 impression, 1 advertiser_id,
                   1 query_id, 1 keyword_id, 1 title_id, 1 description_id, 1 display_url_id,
                   1 AS user_id, 1 AS "position", 1 AS depth
            FROM (VALUES (1,0,'model_train',0),(2,1,'model_train',1),
                         (3,0,'model_validation',1)) AS t(ad_id, oof_fold, data_role, click)
        """)
        for key in ("query", "keyword", "title", "description"):
            con.execute(f"CREATE TABLE lookup_{key}_tokens AS SELECT 1 {key}_id, 'a' tokens")
        for own_click in [0, 1]:
            con.execute(f"UPDATE qualification_base SET click={own_click} WHERE ad_id=1")
            create_feature_view(con)
            ctr = con.execute(
                "SELECT hist_ad_ctr, hist_advertiser_ctr FROM qualification_features ORDER BY ad_id"
            ).fetchall()
            assert ctr[0] == (1.0, 1.0)
            assert ctr[2][0] == (own_click + 1) / 2
