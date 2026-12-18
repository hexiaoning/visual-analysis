#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace portrait_selection {

// Coordinates are in the six calibrated landmark units used by the sampler.
using FaceShape = std::array<double, 6>;

struct RepresentativeSet {
    std::vector<unsigned> indices;
    double mean_distance;
    double worst_excess;
    std::uint64_t visited;
    bool exact;
};

// Keep the two previous results nearest the five-prediction center. Return
// all eligible rows compatible with both, including the fixed rows themselves.
// Every maximal clique of this induced subgraph contains the fixed rows.
std::uint64_t center_options(std::span<const FaceShape> shapes, std::span<const std::uint64_t> distinct,
                             std::uint64_t eligible, std::uint64_t previous, std::uint64_t& fixed);

// The first five rows are the five initial predictions. Each bit of distinct[i]
// indicates whether the corresponding whole portrait may accompany i.
// Calibration rows are historical errors, never landmarks of the query's source.
RepresentativeSet select_representatives(std::span<const FaceShape> shapes,
                                         std::span<const std::uint64_t> distinct,
                                         std::uint64_t eligible,
                                         std::span<const FaceShape> calibration,
                                         std::uint64_t node_limit = 5000000);
}
