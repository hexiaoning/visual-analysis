#include "structure_bank.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace portrait_moments {
namespace {
using namespace cv;
namespace fs = std::filesystem;

constexpr int shifts = 49, samplesPerGroup = 8, maxGroups = 128;
constexpr int cropHeight = 368, cropWidth = 416;
constexpr char signature[] = "VA-EYE-PAIR-01";
const Rect crop(48,104,cropWidth,cropHeight);
const std::array<Rect,4> regions{Rect(128,176,128,112),Rect(256,176,128,112),
                                 Rect(192,248,128,112),Rect(168,328,176,96)};

Mat gray(const Mat& image) {
    if (image.type()!=CV_8UC3 || image.size()!=Size(512,512))
        throw std::invalid_argument("Expected aligned 512x512 BGR8 portrait.");
    Mat p,y;
    image.convertTo(p,CV_32F);
    cvtColor(p,y,COLOR_BGR2GRAY);
    return y;
}

Mat blurAt(const Mat& x,double sigma) {
    Mat out;
    GaussianBlur(x,out,{},sigma);
    return out;
}

Mat magnitudeAt(const Mat& x,int width,double floor=.5) {
    Mat mean,output;
    blur(x.mul(x),mean,{width,width});
    sqrt(mean+floor,output);
    return output;
}

Mat local(const Mat& y) {
    const Mat detail=blurAt(y,.78)-blurAt(y,3.8);
    return detail/magnitudeAt(detail,13,1.8);
}

Mat small(const Mat& y) {
    Mat out;
    resize(y,out,{128,128},0,0,INTER_AREA);
    return out;
}

Point offset(int n) {
    return Point((n%7-3)*8,(n/7-3)*8);
}

Mat descriptor(const Mat& values,Rect area,Point shift) {
    Mat row(1,area.area()/64,CV_32F);
    float* z=row.ptr<float>();
    for (int y=0; y<area.height; y+=8) {
        for (int x=0; x<area.width; x+=8) {
            const double dx=2.*x/area.width-1., dy=2.*y/area.height-1.;
            *z++=static_cast<float>(std::exp(-.55*(dx*dx+dy*dy))) *
                values.at<float>((area.y+y+shift.y)/4,(area.x+x+shift.x)/4);
        }
    }
    row/=norm(row)+.0001;
    return row;
}

void writeBlock(std::ofstream& out,const Mat& block) {
    if (!block.isContinuous()) throw std::logic_error("Non-contiguous structure block.");
    out.write(reinterpret_cast<const char*>(block.data),block.total()*block.elemSize());
    if (!out) throw std::runtime_error("Could not write structure bank.");
}

void readBlock(std::ifstream& in,Mat& block) {
    in.read(reinterpret_cast<char*>(block.data),block.total()*block.elemSize());
    if (!in) throw std::runtime_error("Incomplete structure bank.");
}

struct Hit {
    int sample = 0;
    Point shift;
    double score = -2.;
};

std::vector<Hit> lookup(const Mat& table,const Mat& values,Rect area,bool eye) {
    const Mat query=descriptor(values,area,{});
    std::vector<Hit> hits(table.rows/shifts);
    Mat rows,products;
    for (int i=0;i<static_cast<int>(hits.size());++i) {
        table.rowRange(i*shifts,(i+1)*shifts).convertTo(rows,CV_32F);
        gemm(rows,query,1.,noArray(),0.,products,GEMM_2_T);
        for (int j=0;j<shifts;++j) {
            const Point pos=offset(j);
            const double score=products.at<float>(j)-(eye?.000030:.000040)*pos.dot(pos);
            if (score>hits[i].score) hits[i]={i,pos,score};
        }
    }
    return hits;
}

using Matches = std::array<std::vector<Hit>,4>;
Matches shortlist(const std::array<Mat,4>& index,const Mat& y) {
    Matches candidates,result;
    const auto plane=local(small(y));
    for (int i=0;i<4;++i) candidates[i]=lookup(index[i],plane,regions[i],i<2);
    std::vector<int> ids(candidates[0].size());
    std::iota(ids.begin(),ids.end(),0);
    for (int i : {0,2,3}) {
        auto score = [&](int j) {
            if (i!=0) return candidates[i][j].score;
            const auto& a=candidates[0][j];
            const auto& b=candidates[1][j];
            const Point d=a.shift-b.shift;
            return .45*(a.score+b.score)+.1*candidates[2][j].score-.00006*d.dot(d);
        };
        std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return score(a)>score(b);});
        std::vector<bool> used(ids.size()/samplesPerGroup);
        for (int j:ids) {
            if (used[j/samplesPerGroup]) continue;
            used[j/samplesPerGroup]=true;
            result[i].push_back(candidates[i][j]);
            if (!i) result[1].push_back(candidates[1][j]);
            if (result[i].size()==(i?8u:10u)) break;
        }
    }
    return result;
}

// Transfer only locally aligned luminance detail. Low-frequency lighting and
// all colour channels come from the observation.
Mat registerPatch(const Mat& target,const Mat& reference) {
    auto normalized=[](const Mat& p) {
        Mat half,scaled;
        resize(p,half,{},.5,.5,INTER_AREA);
        local(half).convertTo(scaled,CV_8U,46.,126.);
        return scaled;
    };
    Mat flow,full;
    calcOpticalFlowFarneback(normalized(target),normalized(reference),flow,.5,3,21,4,7,1.5,0);
    resize(flow,full,target.size());
    full=blurAt(2.*full,5.);
    for (int i=0;i<full.rows;++i) {
        auto* line=full.ptr<Vec2f>(i);
        for (int j=0;j<full.cols;++j) {
            line[j]*=static_cast<float>(.85*std::min(1.,13./(norm(line[j])+.001)));
            line[j]+=Vec2f(static_cast<float>(j),static_cast<float>(i));
        }
    }
    Mat warped;
    remap(reference,warped,full,noArray(),INTER_CUBIC,BORDER_REFLECT_101);
    return warped;
}

double correlation(const Mat& x,const Mat& y,const Mat& mask) {
    Scalar mx,my,sx,sy;
    meanStdDev(x,mx,sx,mask);
    meanStdDev(y,my,sy,mask);
    return mean((x-mx[0]).mul(y-my[0]),mask)[0]/std::max(.001,sx[0]*sy[0]);
}

struct Patch {
    Mat detail,shape;
    double score;
};
struct Region {
    Mat gate,focus,base;
    std::vector<Patch> options;
};

Region prepareRegion(const Mat& y,const Mat& bank,Rect area,const std::vector<Hit>& hits) {
    Region r;
    r.gate.create(area.size(),CV_32F);
    r.focus.create(area.size(),CV_8U);
    for (int i=0;i<area.height;++i) {
        for (int j=0;j<area.width;++j) {
            const double radius=std::hypot(2.*j/area.width-1.,2.*i/area.height-1.);
            const double t=std::clamp((1.02-radius)/.38,0.,1.);
            r.gate.at<float>(i,j)=static_cast<float>(t*t*(3.-2.*t));
            r.focus.at<uchar>(i,j)=radius<.76?255:0;
        }
    }
    const Mat block=y(area).clone();
    const Mat features=blurAt(block,3.)-blurAt(block,15.);
    const Mat energy=magnitudeAt(features,45);
    r.base=block-blurAt(block,12.);
    for (const auto& h:hits) {
        const Rect patch=area+h.shift-crop.tl()+Point(0,h.sample*cropHeight);
        Mat ref;
        bank(patch).convertTo(ref,CV_32F);
        Mat sharp=registerPatch(block,ref);
        const Mat low=blurAt(sharp,3.)-blurAt(sharp,15.);
        const Mat contrast=magnitudeAt(blurAt(sharp,2.4)-blurAt(sharp,13.),45);
        const Mat gain=blurAt(cv::min(1.8,cv::max(.4,energy/contrast)),5.);
        const Mat field=(sharp-blurAt(sharp,12.)).mul(gain);
        const Mat limit=2.*cv::max(5.,energy*2.7);
        r.options.push_back({cv::min(limit,cv::max(-limit,field)),blurAt(sharp,1.)-blurAt(sharp,6.),
                            .45*h.score+.55*correlation(features,low,r.focus)});
    }
    return r;
}

// Both eyes share the same sample and alternative. Nose and mouth retain
// their own rankings. Avoid choosing adjacent frames for the second mode.
std::array<int,4> order(const Region& r,const Region* other) {
    std::vector<int> ids(r.options.size());
    std::iota(ids.begin(),ids.end(),0);
    auto score=[&](int i) {
        return other?.5*(r.options[i].score+other->options[i].score):r.options[i].score;
    };
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return score(a)>score(b);});
    auto alternative=[&](int i) {
        auto sim=[&](const Region& z) {
            return correlation(z.options[ids.front()].shape,z.options[i].shape,z.focus);
        };
        return score(i)-.19*(other?.5*(sim(r)+sim(*other)):sim(r));
    };
    const auto it=std::max_element(ids.begin()+1,ids.end(),
                                    [&](int a,int b){return alternative(a)<alternative(b);});
    return {ids[0],*it,ids[1],ids[2]};
}

std::array<Mat,4> synthesize(const Mat& bank,const Matches& matches,const Mat& y) {
    std::array<Mat,4> residual;
    for (auto& delta:residual) delta=Mat::zeros(y.size(),CV_32F);
    std::array<Region,4> blocks;
    for (int i=0;i<4;++i) blocks[i]=prepareRegion(y,bank,regions[i],matches[i]);
    const auto eyes=order(blocks[0],&blocks[1]);
    for (int i=0;i<4;++i) {
        auto& z=blocks[i];
        const auto ranking=i<2?eyes:order(z,nullptr);
        auto pick=[&](int j){return z.options[ranking[j]].detail;};
        const Mat a=pick(0),b=pick(1);
        Mat pooled=(a+pick(2)+pick(3))/3.;
        pooled=pooled.mul(cv::min(1.7,cv::max(.8,magnitudeAt(a,39)/magnitudeAt(pooled,39))));
        const std::array<Mat,4> targets{a,b,pooled,.63*a+.37*pooled};
        const Mat fine=z.base-blurAt(z.base,3.);
        for (int j=0;j<4;++j) {
            const auto& target=targets[j];
            const Mat high=target-blurAt(target,3.)-fine;
            const Mat step=(j<2?.76:(j==2?.60:.46))*(target-z.base)+(j==2?.41:.51)*high;
            residual[j](regions[i])+=z.gate.mul(cv::min(52.,cv::max(-52.,step)));
        }
    }
    return residual;
}
} // namespace

void StructureBank::fit(const fs::path& pairedDirectory,const fs::path& file,Reader read) {
    std::vector<fs::path> groups;
    for (const auto& dir:fs::directory_iterator(pairedDirectory))
        if (dir.is_directory()) groups.push_back(dir.path());
    std::sort(groups.begin(),groups.end());
    if (groups.size()<10 || groups.size()>maxGroups || fs::exists(file) || !read)
        throw std::invalid_argument("Use 10-128 paired folders and a new model path.");
    const int count=static_cast<int>(groups.size())*samplesPerGroup;
    Mat bank(count*cropHeight,cropWidth,CV_8U);
    std::array<Mat,4> lookup;
    for (int n=0;n<4;++n) lookup[n].create(count*shifts,regions[n].area()/64,CV_16F);
    int i=0;
    for (const auto& path:groups) {
        const Mat observed=local(small(gray(read(path/"raw.png"))));
        for (const char* name:{"1.png","3.png","5.png","7.png"}) {
            const Mat y=gray(read(path/name));
            const Mat sharp=local(blurAt(small(y),1.04));
            Mat sample,source,target;
            y(crop).convertTo(sample,CV_8U);
            source=observed;
            target=sharp;
            for (int side=0;side<2;++side,++i) {
                if (side) {
                    flip(sample,sample,1);
                    source.release();
                    flip(observed,source,1);
                    target.release();
                    flip(sharp,target,1);
                }
                sample.copyTo(bank.rowRange(i*cropHeight,(i+1)*cropHeight));
                for (int n=0;n<4;++n) {
                    for (int j=0;j<shifts;++j) {
                        Mat a=descriptor(target,regions[n],offset(j));
                        Mat b=descriptor(source,regions[n],offset(j));
                        Mat row=.81*a+.19*b;
                        row.convertTo(lookup[n].row(i*shifts+j),CV_16F);
                    }
                }
            }
        }
    }
    std::ofstream out(file,std::ios::binary);
    out.write(signature,sizeof(signature));
    out.write(reinterpret_cast<const char*>(&count),sizeof(count));
    writeBlock(out,bank);
    for (const auto& block:lookup) writeBlock(out,block);
    out.close();
    if (!out) throw std::runtime_error("Cannot close structure bank.");
}

StructureBank::StructureBank(const fs::path& file) {
    std::ifstream in(file,std::ios::binary);
    char header[sizeof(signature)]{};
    int count=0;
    in.read(header,sizeof(header));
    in.read(reinterpret_cast<char*>(&count),sizeof(count));
    if (!in || !std::equal(std::begin(header),std::end(header),std::begin(signature)) ||
        count<10*samplesPerGroup || count>maxGroups*samplesPerGroup || count%samplesPerGroup)
        throw std::invalid_argument("Invalid structure bank header.");
    size_t bytes=sizeof(signature)+sizeof(count)+size_t(count)*cropHeight*cropWidth;
    for (const auto& area:regions) bytes+=size_t(count)*shifts*(area.area()/64)*2;
    if (fs::file_size(file)!=bytes) throw std::invalid_argument("Invalid structure bank length.");
    templates.create(count*cropHeight,cropWidth,CV_8U);
    readBlock(in,templates);
    for (int i=0;i<4;++i) {
        index[i].create(count*shifts,regions[i].area()/64,CV_16F);
        readBlock(in,index[i]);
        for (int j=0;j<count;++j) {
            Mat values;
            index[i].rowRange(j*shifts,(j+1)*shifts).convertTo(values,CV_32F);
            if (!checkRange(values,true,nullptr,-1.01,1.01))
                throw std::invalid_argument("Invalid structure descriptor.");
        }
    }
}

std::vector<SharpView> StructureBank::expand(const Mat& raw,const std::vector<SharpView>& base) const {
    Mat y=gray(raw);
    if (base.size()>4) throw std::invalid_argument("Expected at most four prior views.");
    if (base.size()==4 || !inEdgeDomain(raw)) return base;
    auto delta=synthesize(templates,shortlist(index,y),y);
    auto out=base;
    Mat f;
    raw.convertTo(f,CV_32F);
    for (int n:{0,1,3,2}) {
        if (out.size()>=4 || (n>=2 && out.size()>base.size())) break;
        Mat colour;
        cvtColor(delta[n],colour,COLOR_GRAY2BGR);
        SharpView candidate;
        Mat adjusted=f+colour;
        adjusted.convertTo(candidate.image,CV_8U);
        if (!assessStructure(raw,candidate)) continue;
        if (!std::all_of(out.begin(),out.end(),[&](const SharpView& v) {
            return differentShutterViews(v.image,candidate.image);
        })) continue;
        candidate.hypothesis=41+n;
        out.push_back(std::move(candidate));
    }
    return out;
}
} // namespace portrait_moments
