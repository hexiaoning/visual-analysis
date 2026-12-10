"""Cover all two-factor projections of a finite mixed-radix address space."""

from math import isqrt
from numbers import Integral


def pairwise_addresses(radices):
    """Yield a deterministic design that includes every pair of factor levels.

    Each column is a distinct linear form over a finite field with prime order.
    Every two columns therefore range over the full field square. Reducing each
    column to its own radix preserves this property, with duplicate rows removed.
    This does not guarantee coverage of three or more choices together.
    """
    degrees = tuple(radices)
    if not degrees or any(
        not isinstance(radix, Integral) or isinstance(radix, bool) or radix < 1
        for radix in degrees
    ):
        raise ValueError("Expected positive integer radices")
    degrees = tuple(map(int, degrees))
    prime = max(2, len(degrees) - 1, max(degrees))
    while any(prime % divisor == 0 for divisor in range(2, isqrt(prime) + 1)):
        prime += 1

    emitted = set()
    for row in range(prime):
        for other in range(prime):
            fields = [other] + [(row + column * other) % prime for column in range(len(degrees) - 1)]
            address = tuple(value % radix for value, radix in zip(fields, degrees, strict=True))
            if address not in emitted:
                emitted.add(address)
                yield address
