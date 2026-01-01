from repetition.perturb import classify
from repetition.small_sets import matched_context


def test_matched_context_ends_after_second_copy():
    ctx, cyc = matched_context([1, 2], [9, 8] + [5, 6, 7] * 6)
    assert ctx == [1, 2, 9, 8] + [5, 6, 7] * 2 and cyc == [5, 6, 7]
    assert matched_context([1], list(range(50))) is None


def test_same_loop_from_any_starting_point():
    assert classify([6, 7, 5] * 10, [5, 6, 7])["outcome"] == "same"
    assert classify([1, 2] * 10, [5, 6, 7])["outcome"] == "new"
