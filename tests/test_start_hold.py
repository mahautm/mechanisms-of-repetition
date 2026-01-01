import numpy as np
from repetition.start_hold import icl_row, natural_row, runs


def test_runs_and_natural():
    noise = list(range(100, 160))
    x = natural_row(noise + [1, 2, 3] * 65 + [1], -1)
    assert x["started2"] == x["held2"] == x["started4_16"] == x["held4_16"] == x["next64_4"] == 1
    x = natural_row([1, 2, 3] * 5 + list(range(100, 341)), -1)
    assert x["started4"] == 1 and x["held4"] == 0 and x["next64_4"] == 0 and x["started4_16"] == 0
    x = natural_row(list(range(256)), -1)
    assert x["started2"] == 0 and np.isnan(x["held2"])
    assert natural_row([7, 7, 7, 8, 9], -1)["started2"] == 0 and natural_row([7] * 4 + [8, 9], -1)["started2"] == 1
    assert runs([1, 2, 1, 2], 2) == [(4, 0, 4, 2)]


def test_icl():
    P = list(range(10))
    x = icl_row(np.resize(P, 256).tolist(), P)
    assert x["full"] == x["first"] == x["next64_4"] == 1
    x = icl_row(P + [99] * 246, P)
    assert x["copy1"] == 1 and x["full"] == 0 and x["copied"] == 10 and np.isnan(x["next64_4"])
    assert icl_row(P, P)["full"] == 0            # end-of-text after one copy is not a full copy
