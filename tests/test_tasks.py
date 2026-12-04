import math

import pytest
from sympy import isprime

from mechanisms.tasks import factorization, subset_sum


def test_subset_sum(config):
    """Subset-sum instances are reproducible and verifiable.

    Args:
        config: Composed submission configuration.
    """
    public, answer = subset_sum.generate(config["task"], 4)
    assert (public, answer) == subset_sum.generate(config["task"], 4)
    assert len(public["numbers"]) == config["task"]["set_size"]
    assert all(n.bit_length() == config["task"]["bits"] for n in public["numbers"])
    assert subset_sum.verify(public, answer)
    with pytest.raises(ValueError):
        subset_sum.verify(public, dict(indices=[0, 0]))
    with pytest.raises(ValueError):
        subset_sum.verify(public, dict(indices=[True]))


@pytest.mark.parametrize("bits", [32, 128, 512])
def test_factorization(bits):
    """Semiprimes have the requested size and Fermat difficulty.

    Args:
        bits: Bit length of the semiprime.
    """
    spec = dict(bits=bits, fermat_increments=10, generation_attempts=10000)
    public, answer = factorization.generate(spec, 2)
    assert (public, answer) == factorization.generate(spec, 2)
    p, q = int(answer["p"]), int(answer["q"])
    n = int(public["number"])
    assert n.bit_length() == bits and isprime(p) and isprime(q)
    assert (p + q) // 2 - math.isqrt(n) - 1 == 10
    assert factorization.verify(public, answer)
    assert not factorization.verify(public, dict(p="1", q=str(n)))
