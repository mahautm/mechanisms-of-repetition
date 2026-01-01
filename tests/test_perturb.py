import pytest
from repetition.perturb import classify, mismatch

O = list(range(10, 30))                                    # a loop of period 20


def test_same_loop_any_rotation():
    assert classify([1, 2] + (O[7:] + O[:7]) * 4, O)["outcome"] == "same"


def test_near_copy_keeps_the_changed_token():
    e = O[:5] + [99] + O[6:]
    r = classify(e * 4, O)
    assert r["outcome"] == "near" and r["mismatch"] == pytest.approx(0.05)
    assert classify((O + e) * 3, O)["outcome"] == "near"   # alternates old and changed copy


def test_new_none_ended():
    assert classify([5, 6, 7] * 20, O)["outcome"] == "new"
    assert classify(list(range(100, 400)), O)["outcome"] == "none"
    assert classify(list(range(100, 120)), O, eos_pos=20)["outcome"] == "ended"
    assert classify([], O, eos_pos=0)["outcome"] == "ended"


def test_mismatch_needs_a_multiple_of_the_period():
    assert mismatch(O[:7], O) == 1.0 and mismatch(O[3:] + O[:3], O) == 0.0
