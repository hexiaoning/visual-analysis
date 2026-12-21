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

static void writeBounds(const fs::path& output, const std::string& stem,
                        const cv::Mat& observed, const portrait_shutter::Candidate& item) {
    using namespace portrait_shutter;
    const auto boxes=featureRegions(item.motion);
    std::array<cv::Vec3i,3> lo,hi;
    std::ofstream table;
    table.exceptions(std::ios::failbit | std::ios::badbit);
    table.open(output/(stem+"-ranges.tsv"));
    table<<"part\tx\ty\twidth\theight\tchannel\tmin\tlocal_min\tcenter\tlocal_max\tmax\n";
    const char* labels[]={"image_left_eye","image_right_eye","mouth"};
    for (int i=0; i<3; ++i) {
        const auto box=boxes[i];
        const auto all=regionRange(observed,item,box);
        const auto local=regionRange(observed,item,box,Support::Local);
        const auto center=cv::sum(item.image(box));
        lo[i]=local.minimum;
        hi[i]=local.maximum;
        for (int ch=0; ch<3; ++ch) {
            table<<labels[i]<<'\t'<<box.x<<'\t'<<box.y<<'\t'<<box.width<<'\t'<<box.height
                 <<'\t'<<"BGR"[ch]<<'\t'<<all.minimum[ch]<<'\t'<<lo[i][ch]<<'\t'
                 <<int(center[ch])<<'\t'<<hi[i][ch]<<'\t'<<all.maximum[ch]<<'\n';
        }
    }
    table.close();
    // These are diagnostic proofs of compatibility, not additional faces.
    writePng(output/(stem+"-low-witness.png"),featureWitness(observed,item,lo));
    writePng(output/(stem+"-high-witness.png"),featureWitness(observed,item,hi));
}

int wmain(int argc, wchar_t** argv) try {
    const bool features = argc==4 && std::wstring(argv[3])==L"--features";
    if (argc != 3 && !features) {
        std::cerr << "Usage: portrait_shutter input.png new-output-directory [--features]\n";
        return 2;
    }
    cv::setNumThreads(3);
    std::ifstream stream(fs::path(argv[1]), std::ios::binary);
    if (!stream) throw std::runtime_error("Unable to read input");
    std::vector<uchar> bytes(std::istreambuf_iterator<char>{stream}, {});
    auto observed = cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
    auto candidates = portrait_shutter::restore(observed,features);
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
        if (features) writeBounds(output,stem,observed,item);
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
