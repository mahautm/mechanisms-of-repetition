import numpy as np

from repetition.entropy import cycle_entropy, icl_entropy


def test_natural_windows_start_at_the_onset():
    e = np.arange(20.)                              # entropy value = token index
    x = cycle_entropy(e, onset=3, period=4)
    assert [x[f"b{i}"] for i in range(5)] == [3, 7, 11, 15, 19]
    assert x["m1"] == np.mean([3, 4, 5, 6]) and x["m4"] == np.mean([15, 16, 17, 18])


def test_natural_short_generation_is_nan():
    x = cycle_entropy(np.arange(10.), onset=3, period=4)
    assert x["b1"] == 7 and np.isnan(x["b2"]) and np.isnan(x["m2"]) and x["m1"] == 4.5


def test_icl_boundaries_cross_from_prompt_to_generation():
    p = 4                                           # tokens 0..7 are P P; entropy value = index of the predicted token
    x = icl_entropy(np.arange(1., 8.), np.arange(8., 24.), p)
    assert np.isnan(x["b0"]) and [x[f"b{i}"] for i in range(1, 5)] == [4, 8, 12, 16]
    assert x["m1"] == 2 and x["m2"] == 5.5 and x["m3"] == 9.5


def test_mean_rep_counts_only_repeated_copies():
    from repetition.entropy import _row
    gen = [90, 91, 92] + [1, 2, 3, 4] * 4                        # 3 tokens of text, then 4 copies of a 4-token cycle
    ent = [5.0] * 3 + [3.0] * 4 + [0.5] * 12
    x = _row(dict(prompt_id=1, cond="raw64", gen=gen, entropy=ent), None)
    assert (x["onset"], x["period"]) == (3, 4)
    assert x["mean_rep"] == 0.5 and x["mean_loop"] > x["mean_rep"]
