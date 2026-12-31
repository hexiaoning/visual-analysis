// Reference-free ranking against the observed crop, not identity probabilities.
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>

namespace fs = std::filesystem;
namespace {
using cv::Mat;
Mat readImage(const fs::path& path) {
    std::ifstream f(path,std::ios::binary);
    std::vector<uchar> bytes((std::istreambuf_iterator<char>(f)),{});
    if (bytes.empty()) throw std::runtime_error("Missing crop or proposal");
    Mat a=cv::imdecode(bytes,cv::IMREAD_COLOR);
    if (a.size()!=cv::Size(512,512)) throw std::runtime_error("Expected 512px image");
    return a;
}

struct Edges {
    Mat mask, gx, gy, detail;
    explicit Edges(const Mat& p) {
        Mat gray, temp;
        cv::cvtColor(p,gray,cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray,temp,{},1.5);
        cv::Canny(temp,detail,22,48,3,true);
        cv::GaussianBlur(p,temp,{},2.2);
        cv::cvtColor(temp,gray,cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray,temp,{},1.6);
        cv::Canny(temp,mask,12,28,3,true);
        cv::Sobel(temp,gx,CV_32F,1,0);
        cv::Sobel(temp,gy,CV_32F,0,1);
        Mat length;
        cv::magnitude(gx,gy,length);
        cv::max(length,1.,length);
        cv::divide(gx,length,gx);
        cv::divide(gy,length,gy);
    }
};

double agreement(const Edges& a, const Edges& b) {
    int matched=0,total=0;
    for (auto c : std::array<cv::Point,4>{{{198,231},{316,231},{257,282},{258,362}}}) {
        cv::Rect region(c.x-38,c.y-26,77,53);
        std::vector<cv::Point> left,right;
        cv::findNonZero(a.mask(region),left);
        cv::findNonZero(b.mask(region),right);
        total+=int(left.size()+right.size());
        Mat ids(region.size(),CV_32S,cv::Scalar(-1));
        for (int j=0;j<int(right.size());++j) ids.at<int>(right[j])=j;
        std::vector<std::vector<int>> edges(left.size());
        for (size_t i=0;i<left.size();++i) {
            auto p=left[i]+region.tl();
            for (int dy=-3;dy<=3;++dy) for (int dx=-3;dx<=3;++dx) {
                auto q=p+cv::Point(dx,dy);
                if (dx*dx+dy*dy>9 || !region.contains(q)) continue;
                int j=ids.at<int>(q-region.tl());
                if (j>=0 && a.gx.at<float>(p)*b.gx.at<float>(q)+
                    a.gy.at<float>(p)*b.gy.at<float>(q)>=std::sqrt(.75))
                    edges[i].push_back(j);
            }
        }
        std::vector<int> owner(right.size(),-1),seen(right.size(),-1);
        for (int i=0;i<int(left.size());++i) {
            auto augment=[&](auto&& self,int u)->bool {
                for (int v:edges[u]) {
                    if (seen[v]==i) continue;
                    seen[v]=i;
                    if (owner[v]<0 || self(self,owner[v])) {
                        owner[v]=u;
                        return true;
                    }
                }
                return false;
            };
            matched+=augment(augment,i);
        }
    }
    return total ? 2.*matched/total : 0.;
}

int unmatched(const Edges& x, const Edges& y) {
    Mat near,other,closed,labels;
    cv::dilate(y.detail,near,cv::getStructuringElement(cv::MORPH_ELLIPSE,{9,9}));
    cv::bitwise_and(x.detail,~near,other);
    Mat region=other(cv::Rect(115,215,280,85)).clone();
    cv::morphologyEx(region,closed,cv::MORPH_CLOSE,Mat::ones(3,3,CV_8U));
    int n=cv::connectedComponents(closed,labels);
    std::vector<int> counts(n);
    for (int y0=0;y0<region.rows;++y0) for (int x0=0;x0<region.cols;++x0)
        if (region.at<uchar>(y0,x0)) ++counts[labels.at<int>(y0,x0)];
    return *std::max_element(counts.begin(),counts.end());
}
} // namespace

int wmain(int argc,wchar_t** argv) try {
    if (argc!=3) throw std::runtime_error("rank OUTPUT_DIRECTORY IMAGE_COUNT");
    cv::setNumThreads(1);
    cv::ipp::setUseIPP(false);
    int count=std::stoi(argv[2]);
    if (count<1 || count>10000) throw std::runtime_error("Invalid image count");
    std::cout<<"sample,variant,contour_f1,eye_difference,primary,alternative,tied_for_best\n";
    for (int n=1;n<=count;++n) {
        auto read=[&](std::string suffix) {
            return Edges(readImage(fs::path(argv[1])/(std::to_string(n)+"-"+suffix+".png")));
        };
        auto original=read("input");
        std::vector<Edges> proposals;
        std::array<double,4> score{};
        std::array<int,4> delta{};
        for (int i=0;i<4;++i) {
            proposals.push_back(read(std::to_string(i)));
            score[i]=agreement(original,proposals.back());
        }
        int best=int(std::max_element(score.begin(),score.end())-score.begin());
        for (int i=0;i<4;++i)
            delta[i]=std::max(unmatched(proposals[i],proposals[best]),unmatched(proposals[best],proposals[i]));
        const bool tied=std::count(score.begin(),score.end(),score[best])>1;
        int alt=int(std::max_element(delta.begin(),delta.end())-delta.begin());
        // Exploratory threshold selected on the three local photographs.
        for (int i=0;i<4;++i)
            std::cout<<n<<','<<i<<','<<score[i]<<','<<delta[i]<<','<<(i==best)<<','
                     <<(i==alt && delta[i]>=120)<<','<<(tied && score[i]==score[best])<<'\n';
    }
    return 0;
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<std::endl;
    return 1;
}