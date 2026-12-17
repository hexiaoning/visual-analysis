#include "line_inverse.h"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static void writePng(const fs::path& file, const cv::Mat& image) {
    std::vector<uchar> data;
    if (!cv::imencode(".png", image, data)) throw std::runtime_error("PNG encoder failed");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
    out.close();
}

int wmain(int argc, wchar_t** argv) try {
    if (argc != 3) {
        std::cerr << "Usage: portrait_shutter input.png new-output-directory\n";
        return 2;
    }
    cv::setNumThreads(3);
    std::ifstream stream(fs::path(argv[1]), std::ios::binary);
    if (!stream) throw std::runtime_error("Unable to read input");
    std::vector<uchar> bytes(std::istreambuf_iterator<char>{stream}, {});
    auto observed = cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
    auto candidates = portrait_shutter::restore(observed);
    const fs::path output(argv[2]);
    if (!fs::create_directory(output)) throw std::runtime_error("Output must be a new directory");
    std::ofstream report;
    report.exceptions(std::ios::badbit | std::ios::failbit);
    report.open(output / "motions.tsv");
    report << "index\tdx\tdy\tlength\tpeak_score\tmax_replay_error\n";
    int i = 0;
    for (const auto& item : candidates) {
        const auto motion = item.motion;
        const auto replay = portrait_shutter::capture(item.image, motion);
        if (cv::norm(observed,replay,cv::NORM_INF) != 0.)
            throw std::logic_error("Mismatched replay");
        const auto stem = std::to_string(++i);
        writePng(output / (stem + "-candidate.png"), item.image);
        writePng(output / (stem + "-replay.png"), replay);
        report << i << '\t' << motion.dx << '\t' << motion.dy << '\t' << motion.length
               << '\t' << motion.score << "\t0\n";
    }
    report.close();
    std::cout << i << " feasible motion hypotheses. Peak scores are not probabilities.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
