from repetition.collect import loop_is_prompt


def test_rotation_and_exact():
    P = [5, 6, 7, 8]
    assert loop_is_prompt([5, 6, 7, 8], P)
    assert loop_is_prompt([7, 8, 5, 6], P)          # loop starts mid-prompt
    assert not loop_is_prompt([5, 6, 7], P)         # different period
    assert not loop_is_prompt([5, 6, 8, 7], P)      # same tokens, other order
    assert not loop_is_prompt([9], P)
    assert not loop_is_prompt(None, P)


def test_periodic_prompt():
    P = [1, 2, 1, 2, 1, 2]                          # the shortest loop is a divisor of P
    assert loop_is_prompt([1, 2], P)
    assert loop_is_prompt([2, 1], P)
    assert not loop_is_prompt([1, 1], P)
