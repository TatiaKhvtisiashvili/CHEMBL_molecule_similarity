import pandas as pd
import pyarrow as pa

from src.top_n import (
    select_top_n_for_all_sources,
    select_top_n_for_source,
    select_top_n_from_table,
)


def _sim_df(scores, source="S1"):
    return pd.DataFrame(
        {
            "source_chembl_id": source,
            "target_chembl_id": [f"T{i}" for i in range(len(scores))],
            "tanimoto_score": scores,
        }
    )


def _sim_table(scores, score_type=pa.float64()):
    """One source's table as build_top10_dag actually reads it: an Arrow table of
    the two columns it decodes, with source_chembl_id left in the object key."""
    return pa.table(
        {
            "target_chembl_id": pa.array([f"T{i}" for i in range(len(scores))], pa.string()),
            "tanimoto_score": pa.array(scores, score_type),
        }
    )


def test_sorted_descending_and_ranked_to_exactly_top_n():
    out = select_top_n_for_source(_sim_df([0.1, 0.9, 0.5, 0.7, 0.3] * 4))
    assert len(out) == 10
    assert list(out["tanimoto_score"]) == sorted(out["tanimoto_score"], reverse=True)
    assert list(out["rank_in_source"]) == list(range(1, 11))


def test_no_tie_at_cutoff_sets_flag_false():
    # 15 strictly distinct scores -> the rank-10 score is unique
    out = select_top_n_for_source(_sim_df([1.0 - i * 0.01 for i in range(15)]))
    assert not out["has_duplicates_of_last_largest_score"].any()


def test_tie_overflowing_cutoff_sets_flag_true():
    # ranks 1-8 unique, then FIVE molecules share 0.50 -> only 2 fit in slots 9,10
    scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92] + [0.50] * 5
    out = select_top_n_for_source(_sim_df(scores))
    assert len(out) == 10
    flagged = out[out["has_duplicates_of_last_largest_score"]]
    assert len(flagged) == 2
    assert set(flagged["tanimoto_score"]) == {0.50}
    # rows above the cutoff score must NOT be flagged
    assert not out[out["tanimoto_score"] > 0.50]["has_duplicates_of_last_largest_score"].any()


def test_tie_exactly_filling_cutoff_sets_flag_false():
    # exactly 2 molecules share the cutoff score and both fit in slots 9 and 10
    scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92] + [0.50, 0.50] + [0.10]
    out = select_top_n_for_source(_sim_df(scores))
    assert not out["has_duplicates_of_last_largest_score"].any()


def test_fewer_candidates_than_top_n():
    out = select_top_n_for_source(_sim_df([0.9, 0.8, 0.7]))
    assert len(out) == 3
    assert list(out["rank_in_source"]) == [1, 2, 3]
    assert not out["has_duplicates_of_last_largest_score"].any()


def test_all_identical_scores_flags_correctly():
    out = select_top_n_for_source(_sim_df([0.42] * 20))
    assert len(out) == 10
    assert out["has_duplicates_of_last_largest_score"].all()


def test_empty_input_returns_empty():
    assert select_top_n_for_source(_sim_df([])).empty


def test_select_for_all_sources_concatenates():
    by_source = {
        "S1": _sim_df([0.9 - i * 0.01 for i in range(20)], source="S1"),
        "S2": _sim_df([0.8 - i * 0.01 for i in range(20)], source="S2"),
    }
    out = select_top_n_for_all_sources(by_source, ["S1", "S2"])
    assert len(out) == 20
    assert set(out["source_chembl_id"]) == {"S1", "S2"}


# select_top_n_from_table: same semantics as select_top_n_for_source, but the
# table is narrowed at the Arrow level so only the surviving rows are ever
# converted to pandas. It delegates the ranking and flagging to
# select_top_n_for_source, so the cases below cover what the Arrow prefilter
# itself can get wrong, the tie boundary, the narrow score type, and how many
# rows survive, rather than re-running every case above through it.


def _expected(scores):
    """What select_top_n_for_source returns for the same scores."""
    return select_top_n_for_source(_sim_df(scores).drop(columns=["source_chembl_id"]))


def test_from_table_matches_single_source_when_no_ties():
    scores = [1.0 - i * 0.01 for i in range(50)]
    out = select_top_n_from_table(_sim_table(scores))
    expected = _expected(scores)

    assert list(out["target_chembl_id"]) == list(expected["target_chembl_id"])
    assert list(out["tanimoto_score"]) == list(expected["tanimoto_score"])
    assert list(out["rank_in_source"]) == list(range(1, 11))
    assert not out["has_duplicates_of_last_largest_score"].any()


def test_from_table_tie_overflowing_cutoff_sets_flag_true():
    # The prefilter keeps rows scoring >= the cutoff, so all FIVE rows at 0.50
    # reach select_top_n_for_source and the true tie count is still visible.
    scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92] + [0.50] * 5
    out = select_top_n_from_table(_sim_table(scores))
    assert len(out) == 10
    flagged = out[out["has_duplicates_of_last_largest_score"]]
    assert len(flagged) == 2
    assert set(flagged["tanimoto_score"]) == {0.50}
    assert not out[out["tanimoto_score"] > 0.50]["has_duplicates_of_last_largest_score"].any()


def test_from_table_tie_exactly_filling_cutoff_sets_flag_false():
    scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92] + [0.50, 0.50] + [0.10]
    out = select_top_n_from_table(_sim_table(scores))
    assert not out["has_duplicates_of_last_largest_score"].any()


def test_from_table_handles_float32_scores():
    # compute_similarity_dag writes tanimoto_score as float32, so the cutoff is
    # compared against the same narrow type it was taken from.
    scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92] + [0.50] * 5
    out = select_top_n_from_table(_sim_table(scores, score_type=pa.float32()))
    assert len(out) == 10
    assert out["has_duplicates_of_last_largest_score"].sum() == 2


def _spy_on_rows_converted(monkeypatch):
    """Record how many rows reach select_top_n_for_source, i.e. how many rows
    were converted out of Arrow. That count is the whole point of the function."""
    converted = []
    real = select_top_n_for_source

    def spy(df, top_n):
        converted.append(len(df))
        return real(df, top_n)

    monkeypatch.setattr("src.top_n.select_top_n_for_source", spy)
    return converted


def test_from_table_converts_only_the_surviving_rows(monkeypatch):
    converted = _spy_on_rows_converted(monkeypatch)

    out = select_top_n_from_table(_sim_table([i / 1000 for i in range(1000)]))

    assert len(out) == 10
    assert converted == [10]  # not 1000


def test_from_table_converts_the_tied_rows_too(monkeypatch):
    # 8 rows above the cutoff plus all 5 tied at it, dropping any of the tied
    # rows here would silently clear has_duplicates_of_last_largest_score.
    converted = _spy_on_rows_converted(monkeypatch)
    scores = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92] + [0.50] * 5 + [0.1] * 500

    out = select_top_n_from_table(_sim_table(scores))

    assert converted == [13]
    assert out["has_duplicates_of_last_largest_score"].sum() == 2
