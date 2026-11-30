#pragma once

#include <stdexcept>

namespace portrait_selection {

struct TwoTapWeights {
    int first = 1;
    int second = 1;
};

namespace tap_detail {

struct IntegerRange {
    int low;
    int high;
};

inline void validate(TwoTapWeights weights) {
    if (weights.first < 1 || weights.first > 16 || weights.second < 1 || weights.second > 16)
        throw std::invalid_argument("Expected two positive tap weights from 1 to 16");
}

inline int floor_divide(int value, int divisor) {
    return value / divisor - (value % divisor < 0);
}

inline IntegerRange neighbor(int observed, IntegerRange known, TwoTapWeights weights) {
    if (weights.first == weights.second)
        return {2 * observed - 1 - known.high, 2 * observed - known.low};
    const int sum = weights.first + weights.second;
    const int low = sum * observed - sum / 2 - weights.first * known.high;
    const int high = sum * observed + (sum - 1) / 2 - weights.first * known.low;
    return {-floor_divide(-low, weights.second), floor_divide(high, weights.second)};
}

} // namespace tap_detail
} // namespace portrait_selection
