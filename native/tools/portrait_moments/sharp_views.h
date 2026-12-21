#pragma once
#include <array>
#include <functional>
#include <vector>
#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

namespace portrait_moments {
cv::Mat screenInput(const cv::Mat &image);
bool clippedEye(const cv::Mat &image);
cv::Mat conditionedGuide(const cv::Mat& raw, const cv::Mat& phase, bool limitReflection = false);
cv::Mat diffusePortrait(const cv::Mat& raw, bool* glare = nullptr);
cv::Mat expressionGuide(const cv::Mat& raw, int mode);
using FacePoints = std::array<cv::Point2d,98>;
bool sampleFacePoints(const cv::Mat& image, ov::InferRequest& request, cv::Vec3f crop, FacePoints& points);
cv::Mat sampleBorder(const cv::Mat& draft, const cv::Mat& source);
cv::Mat expressionWeights(const FacePoints& p, int side);
bool reliableExpressionPose(const FacePoints& a, const FacePoints& b);
cv::Mat restoreLocalTexture(const cv::Mat& fused, const cv::Mat& draft, const std::vector<cv::Mat>& references);
bool retainsFeatureTexture(const cv::Mat& trial, const cv::Mat& reference);
struct SharpView;
std::vector<SharpView> residualPortraits(const cv::Mat& raw,const cv::Mat& primary,
                                          const std::function<cv::Mat()>& correct);
std::vector<SharpView> featureAnchors(const cv::Mat& raw,const cv::Mat& primary,const cv::Mat& reflected);
std::vector<SharpView> resolveTexture(const cv::Mat& raw, const std::vector<SharpView>& controls,
                                      const std::vector<cv::Mat>& fused, const std::vector<cv::Mat>& drafts, bool adaptive = false);
cv::Mat projectAppearance(const cv::Mat& phase, const cv::Mat& draft);
cv::Mat phaseTexture(const cv::Mat& phase, const cv::Mat& draft);
cv::Mat fusePhaseDetail(const cv::Mat& phase, const cv::Mat& draft);
cv::Mat anchorExposure(const cv::Mat& raw, const cv::Mat& generated, double scale);
bool corroboratedAppearance(const cv::Mat& a, const cv::Mat& b, const cv::Mat& x, const cv::Mat& y);

struct SharpView {
    cv::Mat image;
    double replay = 0., detail = 0., support = 0.;
    int hypothesis = 0;
};
// The two generated drafts are fitted independently to the same observation.
std::vector<SharpView> lightCandidates(const cv::Mat& raw, const std::vector<cv::Mat>& drafts);
std::vector<SharpView> refineGradientPair(const cv::Mat& raw, const cv::Mat& draft, const std::vector<SharpView>& original);
bool inEdgeDomain(const cv::Mat& raw);
std::vector<SharpView> edgeCandidates(const cv::Mat& raw, const std::vector<cv::Mat>& guides, const cv::Mat& draft);
cv::Mat edgePortrait(const cv::Mat& raw, const cv::Mat& shutter, const cv::Mat& draft, bool conservative);
cv::Mat fitPortrait(const cv::Mat& raw, const cv::Mat& draft, bool calibrated = false);
bool assessDirectional(const cv::Mat& raw, SharpView& view);
std::vector<SharpView> selectComponents(const cv::Mat& raw, std::vector<SharpView> primary,
                                        const cv::Mat& exposure, const cv::Mat& refined);
std::vector<SharpView> selectReflectance(const cv::Mat& raw, const std::array<cv::Mat, 2>& drafts);
std::vector<SharpView> selectFitted(const cv::Mat& raw, const std::array<cv::Mat, 2>& pair);

std::vector<SharpView> finishTrajectory(const cv::Mat& raw, const std::vector<cv::Mat>& states,
                                        const std::vector<cv::Mat>& drafts);
std::vector<SharpView> combineTrajectory(const cv::Mat& raw, const std::vector<cv::Mat>& states,
                                         const std::vector<SharpView>& renders);
std::vector<SharpView> mergeComponent(const cv::Mat& raw, std::vector<SharpView> existing,
                                      SharpView proposed);
std::vector<SharpView> profileViews(const cv::Mat& raw, const std::vector<SharpView>& original);
void appendAlignedView(const cv::Mat& raw, const cv::Mat& draft, int id, std::vector<SharpView>& result);
cv::Mat lineEstimate(const cv::Mat& raw);
// Zero when any frame or the integrated exposure is unsupported.
double motionAgreement(const cv::Mat& raw, const std::array<cv::Mat, 4>& views);
std::vector<SharpView> motionViews(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes, bool useMotion);
SharpView lineView(const cv::Mat& raw, const cv::Mat& estimate);
std::vector<SharpView> supportedDetails(const cv::Mat& raw, const std::vector<SharpView>& original,
                                       bool regional = false);
void retainLine(std::vector<SharpView>& views, const SharpView& line);
std::vector<SharpView> shutterDetails(const cv::Mat& raw, const std::vector<SharpView>& original,
                                      ov::InferRequest& request);
bool differentFaceShape(const cv::Mat& first, const cv::Mat& second);
cv::Mat reflectionGuide(const cv::Mat& raw);
// Per-time diagnostic predictions include rejected views. They are not
// interchangeable with the filtered list returned by phaseViews.
struct PhaseTrace {
    std::array<SharpView, 4> views{};
    std::array<bool, 4> eligible{};
    std::array<int, 4> rank{}; // One-based, zero if not published.
};
std::vector<SharpView> projectMotion(const cv::Mat& raw, const std::vector<SharpView>& initial,
                                     const std::vector<cv::Mat>& phases, const std::vector<cv::Mat>& drafts);
std::vector<SharpView> completeSamples(const cv::Mat& raw, const PhaseTrace& trace,
                                       const std::vector<cv::Mat>& drafts, const std::vector<SharpView>& initial,
                                       bool pose);
enum class PhaseMode { Direct, Lights, Supplement, Reflected };
cv::Mat reflectedObservation(const cv::Mat& raw,cv::Mat& missing);
double visibleAgreement(const cv::Mat& raw,const cv::Mat& portrait,const cv::Mat& missing);
cv::Mat transferSupportedDetail(const cv::Mat& target,const cv::Mat& donor);
bool refineAperture(const cv::Mat& raw,std::vector<SharpView>& views);
bool preferVisibleDetail(SharpView& current,const SharpView& trial);
bool retainLayer(const cv::Mat& raw,const cv::Mat& missing,SharpView v,std::vector<SharpView>& views);
bool retainHighlight(const cv::Mat& raw,const cv::Mat& draft,std::vector<SharpView>& views);
class SharpGenerator {
  public:
    std::vector<SharpView> featureViews(const cv::Mat& raw);
    std::vector<SharpView> residualViews(const cv::Mat& raw);
    void refineSingle(const cv::Mat& raw,std::vector<SharpView>& views);
    void appendLayers(const cv::Mat& raw,std::vector<SharpView>& views);
    void appendHighlight(const cv::Mat& raw,std::vector<SharpView>& views);
    SharpGenerator(ov::Core &core, const std::wstring &path, const std::string &device);
    std::vector<SharpView> trajectory(const cv::Mat& raw, ov::InferRequest& motion, bool combine = false);
    std::vector<SharpView> reflectedPhases(const cv::Mat& raw, const cv::Mat& first, const cv::Mat& last);
    std::vector<SharpView> phaseLighting(const cv::Mat& raw, const cv::Mat& first, const cv::Mat& last);
    std::vector<SharpView> visibleLid(const cv::Mat& raw);
    std::vector<SharpView> expressions(const cv::Mat& raw, std::vector<cv::Mat>* audit = nullptr);
    std::vector<SharpView> renderMotion(const cv::Mat& raw, const PhaseTrace& local,
                                        const std::vector<SharpView>& motion,
                                        ov::InferRequest& geometry, std::vector<cv::Mat>* audit = nullptr, bool project = false);
    std::vector<SharpView> sampleExpressions(const cv::Mat& raw, const PhaseTrace& trace,
                                              ov::InferRequest& geometry, std::vector<cv::Mat>* audit = nullptr, bool explore = false);
    std::vector<SharpView> conditioned(const cv::Mat& raw, const PhaseTrace& trace,
                                       std::vector<cv::Mat>* audit = nullptr, ov::InferRequest* geometry = nullptr,
                                       bool optical = false, bool fusion = false, bool resolved = false, bool adaptive = false);
    void appendAnchored(const cv::Mat& raw, ov::InferRequest& geometry, std::vector<SharpView>& views,
                        std::vector<cv::Mat>* audit = nullptr);
    std::vector<SharpView> lids(const cv::Mat& raw, ov::InferRequest& motion);
    std::vector<SharpView> reframed(const cv::Mat& raw, ov::InferRequest& motion);
    std::vector<SharpView> combinedRecall(const cv::Mat& raw, ov::InferRequest& motion);
    std::vector<SharpView> components(const cv::Mat& raw, ov::InferRequest& motion);
    std::vector<SharpView> directional(const cv::Mat& raw);
    std::vector<SharpView> reflectance(const cv::Mat& raw);
    std::vector<SharpView> motion(const cv::Mat& raw, const cv::Mat& combined, const cv::Mat& guide);
    std::vector<SharpView> gradients(const cv::Mat& raw, const std::vector<cv::Mat>& guides);
    std::vector<SharpView> lighting(const cv::Mat& raw, const std::vector<cv::Mat>& guides);
    std::vector<SharpView> edges(const cv::Mat& raw, const std::vector<cv::Mat>& guides);
    std::vector<SharpView> shutter(const cv::Mat& raw, const std::vector<cv::Mat>& guides);
    std::vector<SharpView> fitted(const cv::Mat& raw, const cv::Mat& endpoint, bool calibrated = false);
    std::vector<cv::Mat> generate(const cv::Mat &raw, const std::vector<cv::Mat> &exposure,
                                  bool endpointsOnly = false);

  private:
    ov::InferRequest encoder, decoder;
    using Features = std::vector<ov::Tensor>;
    Features encode(const cv::Mat &guide);
    cv::Mat decode(const Features &features);
};

int weakestPortraitAxis(const cv::Mat& raw);
std::vector<SharpView> extendMotionAxes(const cv::Mat& raw, std::vector<SharpView> retained,
                                        ov::InferRequest* refinement = nullptr);
std::vector<SharpView> representativePhases(const std::vector<SharpView>& eligible);
std::vector<SharpView> phaseCover(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes,
                                  ov::InferRequest& primary, ov::InferRequest& alternate);
// Full diagnostic bank, including rejected temporal and unordered predictions.
struct ModeTrace {
    std::array<cv::Mat, 8> temporal;
    PhaseTrace residual;
};
double contourAdvantage(const std::array<float,4>& old, const std::array<float,4>& candidate,
                        double oldDetail, double newDetail);
void preferCleanModes(const cv::Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                      ov::InferRequest& judge, std::array<std::array<float,4>,12>& scores);
std::array<cv::Mat,4> focusTrajectory(const cv::Mat& raw, const std::array<cv::Mat,4>& frames);
void focusPortraits(const cv::Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                    std::vector<cv::Mat>* audit = nullptr);
bool applyMotionDetail(const cv::Mat& raw, const std::array<cv::Mat,4>& proposed, int branch,
                       std::vector<SharpView>& views, std::array<cv::Mat,4>& accepted);
double adjacentAgreement(const cv::Mat& raw, const std::array<cv::Mat, 4>& frames);
std::array<cv::Mat,3> photographStages(const cv::Mat& phase,const cv::Mat& draft);
cv::Mat relightExpression(const cv::Mat& raw,const cv::Mat& image);
cv::Mat contourTexture(const cv::Mat& phase,const cv::Mat& rendered);
std::vector<SharpView> contourMotion(const cv::Mat& raw,const std::vector<SharpView>& initial,
                                    const std::array<std::array<cv::Mat,4>,3>& paths,const std::vector<cv::Mat>& phases,
                                    const std::vector<cv::Mat>& drafts,const std::vector<cv::Mat>& rendered,
                                    bool photographic=false,std::vector<std::array<cv::Mat,3>>* audit=nullptr,
                                    bool consensus=false);
void preferPhotoDetail(const cv::Mat& raw,const std::vector<std::array<cv::Mat,3>>& stages,
                       std::vector<SharpView>& selected);
struct ShutterFit {
    std::array<cv::Mat,4> frames;
    std::array<cv::Point,4> offsets{};
    double before=0.,after=0.;
};
void preferExposureDetail(const cv::Mat& raw,const std::vector<cv::Mat>& drafts,
                          const std::array<ShutterFit,3>& paths,std::vector<SharpView>& views);
cv::Point2d shutterAxis(const cv::Mat& raw);
void preferTravel(const cv::Mat& raw,const std::vector<cv::Mat>& drafts,std::vector<SharpView>& views);
bool differentAppearance(const cv::Mat& a,const cv::Mat& b);
std::array<cv::Mat,4> renderExposure(const std::array<cv::Mat,4>& path,const std::vector<SharpView>& seeds);
void extendAppearances(const cv::Mat& raw,const std::array<std::array<cv::Mat,4>,3>& paths,
                       std::vector<SharpView>& views,std::array<ShutterFit,3>* audit=nullptr);
std::array<cv::Mat,4> shutterInverse(const cv::Mat& raw,const std::array<cv::Mat,4>& frames,
                                     const std::vector<cv::Mat>& drafts,std::array<cv::Point,4>& offsets);
std::vector<SharpView> integrateMotion(const cv::Mat& raw,const std::vector<SharpView>& initial,
                                      const std::array<std::array<cv::Mat,4>,3>& paths,const std::vector<cv::Mat>& drafts,
                                      std::array<ShutterFit,3>* audit=nullptr);
bool balanceCentralPhase(const cv::Mat& raw, const std::array<cv::Mat, 4>& frames, std::vector<SharpView>& views);
bool preferCentralPhase(const cv::Mat& raw, const std::array<cv::Mat, 4>& frames, std::vector<SharpView>& views);
void appendLocalMotion(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes, ov::InferRequest& request,
                       std::vector<SharpView>& views, std::vector<cv::Mat>* audit = nullptr, bool central = false, bool balance = false);
void refineInMotion(const cv::Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                    ov::InferRequest& request, std::vector<cv::Mat>* audit = nullptr);
void polishPortraits(const cv::Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                      ov::InferRequest& request, std::vector<cv::Mat>* trials = nullptr);
std::vector<SharpView> phaseModes(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes,
                                  ov::InferRequest& primary, ov::InferRequest& alternate,
                                  ov::InferRequest& modes, ModeTrace* trace = nullptr, bool bankOnly = false);
std::vector<SharpView> phasePair(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes,
                                 ov::InferRequest& primary, ov::InferRequest& alternate, bool recall = false);
std::vector<SharpView> phaseScales(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes,
                                   ov::InferRequest& exposure, ov::InferRequest& correction);
std::vector<SharpView> phaseViews(const cv::Mat& raw, const std::array<cv::Mat, 4>& changes,
                                  ov::InferRequest& request, SharpGenerator* generator = nullptr,
                                  PhaseMode mode = PhaseMode::Direct, PhaseTrace* trace = nullptr);
// Append at most one result per distinct appearance, preserving every base view.
void appendPhasePortraits(std::vector<SharpView>& views, const std::vector<SharpView>& generated);
cv::Mat colorPortrait(const cv::Mat& guide, const cv::Mat& draft);
std::vector<SharpView> colorViews(const cv::Mat& raw, const std::vector<cv::Mat>& guides,
                                  const std::vector<cv::Mat>& drafts, ov::InferRequest& landmarks);
std::vector<SharpView> projectedViews(const cv::Mat& raw, const std::vector<cv::Mat>& views,
                                      const std::vector<cv::Mat>& drafts, ov::InferRequest& landmarks,
                                      bool evidence = false);
std::vector<SharpView> exposureDetail(const cv::Mat &raw, const std::vector<cv::Mat> &views,
                                     const std::vector<cv::Mat> &drafts);
std::array<double, 4> localAppearanceResiduals(const cv::Mat& a, const cv::Mat& b);
bool differentShutterViews(const cv::Mat& a, const cv::Mat& b);
bool changedRegions(const cv::Mat &a, const cv::Mat &b, std::array<double, 4> &fine);
std::vector<int> compatibleSet(const std::vector<unsigned>& rows, const std::vector<double>& quality,
                               unsigned preferredSingles = 0);
std::vector<SharpView> sharpCover(const cv::Mat& raw, const std::vector<std::vector<cv::Mat>>& families,
                                  ov::InferRequest& landmarks);
std::vector<SharpView> selectSharp(const cv::Mat &raw, const std::vector<cv::Mat> &drafts,
                                   ov::InferRequest &landmarks);
}
