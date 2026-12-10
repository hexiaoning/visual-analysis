"""Address distinct regional selections under an exact additive sensor budget."""

from bisect import bisect_right
from itertools import accumulate
from numbers import Integral


def _suffix_sums(groups):
    sums = [0]
    result = [sums]
    for group in reversed(groups):
        sums = [partial + value for value in group for partial in sums]
        result.append(sums)
    return result[::-1]


class SeparableBudget:
    """Count and address all choices with total cost at most the budget.

    Costs are signed integers. Equal costs can represent distinct choices.
    Keeping only half-domain sums supports exact addressing without storing the
    entire catalogue.
    """

    def __init__(self, groups, budget):
        self.groups = tuple(tuple(group) for group in groups)
        if (not isinstance(budget, Integral) or any(not group for group in self.groups)
                or any(not isinstance(v, Integral) for group in self.groups for v in group)):
            raise ValueError("Expected nonempty integer choices and an integer budget")
        self.groups = tuple(tuple(map(int, group)) for group in self.groups)
        self.budget = int(budget)
        # Split by product size to keep unusually large groups from being
        # concentrated in a half with many other choices.
        prefix = list(accumulate((len(g) for g in self.groups), lambda a, b: a*b, initial=1))
        total = prefix[-1]
        self.split = min(range(len(prefix)), key=lambda i: max(prefix[i], total//prefix[i]))
        self.left = _suffix_sums(self.groups[:self.split])
        self.right = [sorted(values) for values in _suffix_sums(self.groups[self.split:])]
        self.count = self._count(0, self.budget)

    def _count(self, start, budget):
        if start >= self.split:
            return bisect_right(self.right[start-self.split], budget)
        return sum(bisect_right(self.right[0], budget-offset) for offset in self.left[start])

    def decode(self, address):
        if not isinstance(address, Integral) or not 0 <= address < self.count:
            raise ValueError("Address is outside the certified catalogue")
        remaining = self.budget
        digits = []
        for i, group in enumerate(self.groups):
            for j, cost in enumerate(group):
                count = self._count(i+1, remaining-cost)
                if address < count:
                    digits.append(j)
                    remaining -= cost
                    break
                address -= count
        return tuple(digits)

    def encode(self, digits):
        digits = tuple(digits)
        if len(digits) != len(self.groups):
            raise ValueError("Expected one choice per group")
        remaining = self.budget
        address = 0
        for i, (digit, group) in enumerate(zip(digits, self.groups, strict=True)):
            if not isinstance(digit, Integral) or not 0 <= digit < len(group):
                raise ValueError("One choice is outside its group")
            address += sum(self._count(i+1, remaining-cost) for cost in group[:digit])
            remaining -= group[digit]
        if remaining < 0:
            raise ValueError("Combined choices exceed the certified budget")
        return address


def maximize_measure(costs, measures, budget):
    """Return a best measure and its choices for independent additive groups."""
    costs = tuple(tuple(group) for group in costs)
    measures = tuple(tuple(group) for group in measures)
    if (not isinstance(budget, Integral) or len(costs) != len(measures)
            or any(not row or len(row) != len(value) for row, value in zip(costs, measures, strict=True))
            or any(not isinstance(item, Integral) for groups in (costs, measures)
                   for row in groups for item in row)):
        raise ValueError("Expected corresponding integer costs and measures")
    minimum_remaining = [0]
    for group in reversed(costs):
        minimum_remaining.append(minimum_remaining[-1] + int(min(group)))
    frontier = {0: (0, ())}
    for i, (group, values) in enumerate(zip(costs, measures, strict=True)):
        budget_now = int(budget) - minimum_remaining[len(costs)-i-1]
        expanded = {}
        for previous_cost, (previous_measure, prefix) in frontier.items():
            for digit, (cost, value) in enumerate(zip(group, values, strict=True)):
                total = previous_cost + int(cost)
                if total > budget_now:
                    continue
                gain = previous_measure + int(value)
                other = expanded.get(total)
                if other is None or gain > other[0]:
                    expanded[total] = (gain, (*prefix, digit))
        frontier = {}
        best = None
        for cost, row in sorted(expanded.items()):
            if best is None or row[0] > best:
                best = row[0]
                frontier[cost] = row
    if not frontier or min(frontier) > budget:
        return None
    return max(frontier.values(), key=lambda row: row[0])
