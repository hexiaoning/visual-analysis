#include "incident_reports.h"
#include "local_images.h"
#include "workspace_theme.h"

#include <Windows.h>
#include <wincrypt.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <map>
#include <set>

namespace visual::incident {
namespace {

namespace fs=std::filesystem;
using Counts=std::map<std::string,int>;
using Values=std::vector<std::pair<std::string,Json>>;
const Strings details={
    "接警单编号","报警时间","警情地址","事件详情","警情类别","报警类别","报警类型","报警子类","报警细类","反馈内容",
    "处理结果","联系电话","案类","专项标签","分类标签","命中依据","冲突证据","待复核","人工处理","警区",
    "社区民警","地址状态","匹配方式","匹配置信度","源文件","源工作表","源行号"
};
constexpr std::array periods={"本期","上期","去年同期","环比","同比"};
const Strings buckets={"盗窃","电信诈骗","双抢","涉黄／涉赌","纠纷／求助","其他"};
constexpr COLORREF colors[]={RGB(31,89,191),RGB(54,133,198),RGB(86,158,149),RGB(165,113,72),RGB(132,114,172),RGB(131,152,168)};

std::string get(const Json& row,const std::string& key) {return describe(row.value(key,Json{}));}
std::string zone(const Json& row) {
    const auto name=get(row,"警区");
    return name.empty()?"未分派":name;
}
bool feedback(const Json& row) {return !get(row,"反馈内容").empty() || !get(row,"处理结果").empty();}
std::string bucket(const Json& row) {
    const auto primary=get(row,"案类");
    if(primary=="盗窃" || primary=="入室盗窃" || primary=="扒窃" || primary=="盗窃车内财物") return "盗窃";
    if(primary=="电信诈骗" || primary=="双抢") return primary;
    if(primary=="涉黄" || primary=="涉赌") return "涉黄／涉赌";
    const auto original=get(row,"警情类别");
    if(original.find("纠纷")!=original.npos || original.find("求助")!=original.npos) return "纠纷／求助";
    return "其他";
}
std::string rate(size_t now,size_t previous) {
    if(!previous) return now?"新增":"持平";
    return std::format("{:+.1f}%",100.*(double(now)-double(previous))/double(previous));
}
std::string ratio(int count,size_t total) {
    return total?std::format("{:.1f}%",100.*double(count)/double(total)):"—";
}
void safeExport(const fs::path& target,const Strings& sources) {
    if(_wcsicmp(target.extension().c_str(),L".xlsx")!=0)
        throw std::invalid_argument("请选择 .xlsx 作为 Excel 导出扩展名。");
    const auto proposed=localPath(target);
    for(const auto& entry:sources) {
        const auto source=localPath(textPath(entry));
        std::error_code error;
        if(_wcsicmp(source.c_str(),proposed.c_str())==0 || fs::equivalent(source,proposed,error))
            throw std::invalid_argument("请选择与原始警情工作簿不同的导出位置。");
    }
}
Json detail(const Json& record) {
    Json out=Json::array();
    for(const auto& column:details) {
        auto item=record.value(column,Json(""));
        if(column=="报警时间" && item.is_string() && !item.get_ref<const std::string&>().empty()) {
            auto date=item.get<std::string>();
            if(date.size()==19) {
                date[10]='T';
                item=Json{{"date",date}};
            }
        } else if(item.is_array() || item.is_boolean()) item=describe(item);
        out.push_back(std::move(item));
    }
    return out;
}

enum class ChartType { Bars, Line, Stacked, Share, Heat };
struct Chart {std::string title; Values values; ChartType type=ChartType::Bars;};
struct Table {std::string title; Strings headings; Records rows;};
struct Page {std::string name; Values headline; std::vector<Chart> charts; std::vector<Table> tables;};

Values ranked(const Counts& counts) {
    Values result;
    for(const auto& [name,count]:counts) result.emplace_back(name,count);
    std::ranges::stable_sort(result,[](const Values::value_type& a,const Values::value_type& b) {
        return a.second.get<int>()>b.second.get<int>();
    });
    return result;
}

std::array<Page,3> pagesFor(const std::string& month) {
    using namespace std::chrono;
    const auto first=parseDay(month+"-01");
    const auto selected=year_month_day(first);
    const auto lastDay=[](year_month monthOfYear) {return sys_days(monthOfYear/last);};
    auto final=lastDay(selected.year()/selected.month());
    const auto today=parseDay(localDate());
    if(today>=first && today<=final) final=today;
    const auto duration=final-first;
    const auto previousMonth=selected.year()/selected.month()-months(1);
    const auto sameMonth=selected.year()/selected.month()-years(1);
    const auto lastStart=sys_days(previousMonth/1);
    const auto yearStart=sys_days(sameMonth/1);
    const auto rows=query({dateText(first),dateText(final)});
    const auto preceding=query({dateText(lastStart),dateText(std::min(lastDay(previousMonth),lastStart+duration))});
    const auto oneYear=query({dateText(yearStart),dateText(std::min(lastDay(sameMonth),yearStart+duration))});
    const auto lastThirty=query({dateText(final-days(29)),dateText(final)});
    const auto all=query({"0001-01-01","9999-12-31"});
    Counts zones,priorZones,perDay,types;
    std::array<int,24> hours{};
    std::map<std::pair<std::string,std::string>,int> structure;
    int night=0,disputes=0,resolved=0,assigned=0,review=0;
    for(const auto& row:rows) {
        ++zones[zone(row)];
        const auto name=bucket(row);
        ++types[name];
        ++structure[{zone(row),name}];
        const auto timestamp=get(row,"报警时间");
        if(timestamp.size()>=13) {
            const auto hour=std::stoi(timestamp.substr(11,2));
            if(hour>=0 && hour<24) {
                ++hours[static_cast<size_t>(hour)];
                if(hour<6 || hour==23) ++night;
            }
        }
        if(!get(row,"警区").empty()) ++assigned;
        if(row.value("待复核",false)) ++review;
        if(get(row,"警情类别").find("纠纷")!=std::string::npos) {
            ++disputes;
            resolved+=feedback(row);
        }
    }
    for(const auto& row:preceding) ++priorZones[zone(row)];
    for(const auto& row:lastThirty) ++perDay[get(row,"报警时间").substr(0,10)];
    Values daily,clockShares,typesShare,weekly;
    for(auto day=final-days(29);day<=final;day+=days(1)) {
        const auto key=dateText(day);
        daily.emplace_back(key.substr(5),perDay[key]);
        if(day>=final-days(6)) weekly.emplace_back(key.substr(5),perDay[key]);
    }
    for(size_t hour=0;hour<hours.size();++hour) clockShares.emplace_back(std::format("{:02}时",hour),hours[hour]);
    for(const auto& name:buckets) if(types[name]) typesShare.emplace_back(name,types[name]);
    auto zonesOrder=ranked(zones);
    for(const auto& [name,count]:priorZones) if(!zones.contains(name)) zonesOrder.emplace_back(name,0);
    Values stacked;
    Table changes{"各警区环比",{"警区","本期","上月同期","变化"},{}};
    Table structureTable{"各警区案类结构",{"警区"},{}};
    structureTable.headings.insert(structureTable.headings.end(),buckets.begin(),buckets.end());
    for(const auto& [name,count]:zonesOrder) {
        Json series=Json::array(),entry=Json::array({name});
        for(const auto& type:buckets) {
            const auto quantity=structure[{name,type}];
            series.push_back(quantity);
            entry.push_back(quantity);
        }
        stacked.emplace_back(name,std::move(series));
        structureTable.rows.push_back(std::move(entry));
        const auto prior=priorZones[name];
        changes.rows.push_back(Json::array({name,count,prior,rate(count.get<size_t>(),static_cast<size_t>(prior))}));
    }
    const auto service=setting("service:"+month,Json::object());
    Values figures,serviceCounts;
    for(size_t i=0;i<serviceFields().size();++i) {
        const auto& label=serviceFields()[i];
        const auto amount=service.value(label,Json("待填报"));
        if(i<4) figures.emplace_back(label,amount);
        else if(amount.is_number()) serviceCounts.emplace_back(label,amount);
    }
    Table recent{"近7天警情记录",{"日期","警区","类别","处置状态"},{}};
    for(auto row=lastThirty.rbegin();row!=lastThirty.rend() && recent.rows.size()<8;++row) {
        const auto timestamp=get(*row,"报警时间").substr(0,10);
        if(timestamp<dateText(final-days(6))) break;
        recent.rows.push_back(Json::array({timestamp.substr(5),zone(*row),bucket(*row),feedback(*row)?"有处置反馈":"待反馈"}));
    }
    return {{
        {"总览",{{"累计警情",all.size()},{"本月警情",rows.size()},{"夜间警情",std::to_string(night)+" · "+ratio(night,rows.size())},
                 {"上月同期环比",rate(rows.size(),preceding.size())},{"去年同期同比",rate(rows.size(),oneYear.size())}},
            {{"近30天走势",daily,ChartType::Line},{"24小时时段",clockShares},{"类型占比",typesShare,ChartType::Share},
             {"警区分布",ranked(zones)}},{}},
        {"警区对比",{{"覆盖警区",zones.size()},{"已分派",assigned},{"待复核",review}},
            {{"警区警情量",ranked(zones)},{"警区案件结构",stacked,ChartType::Stacked},
             {"警区示意热区",ranked(zones),ChartType::Heat},{"上月同期警区警情",ranked(priorZones)}},
            {changes,structureTable}},
        {"为民服务",figures,
            {{"服务台账",serviceCounts},{"纠纷处结",{{"纠纷",disputes},{"有处置反馈",resolved}}},
             {"近7天警情按日汇总",weekly,ChartType::Line}},
            {{"纠纷处结率",{"纠纷","有处置反馈","处结率"},{Json::array({disputes,resolved,ratio(resolved,static_cast<size_t>(disputes))})}},
             recent}}
    }};
}

double sum(const Json& value) {
    if(value.is_array()) {
        double count=0;
        for(const auto& item:value) count+=sum(item);
        return count;
    }
    return value.is_number()?std::max(0.,value.get<double>()):0.;
}

class Poster {
public:
    Poster() {
        BITMAPINFO info{};
        info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth=3840;
        info.bmiHeader.biHeight=-2160;
        info.bmiHeader.biPlanes=1;
        info.bmiHeader.biBitCount=32;
        info.bmiHeader.biCompression=BI_RGB;
        dc_=CreateCompatibleDC(nullptr);
        dib_=CreateDIBSection(dc_,&info,DIB_RGB_COLORS,&bits_,nullptr,0);
        if(!dc_ || !dib_ || !bits_) {
            if(dib_) DeleteObject(dib_);
            if(dc_) DeleteDC(dc_);
            throw std::runtime_error("无法创建平安大屏画布。");
        }
        prior_=SelectObject(dc_,dib_);
        SetMapMode(dc_,MM_ANISOTROPIC);
        SetWindowExtEx(dc_,1920,1080,nullptr);
        SetViewportExtEx(dc_,3840,2160,nullptr);
        SetBkMode(dc_,TRANSPARENT);
    }
    ~Poster() {
        SelectObject(dc_,prior_);
        DeleteObject(dib_);
        DeleteDC(dc_);
    }
    Poster(const Poster&)=delete;
    Poster& operator=(const Poster&)=delete;
    void fill(RECT area,COLORREF color) const {theme::fill(dc_,area,color);}
    void text(std::string_view value,RECT area,int size,COLORREF ink,bool bold=false,UINT align=DT_LEFT) const {
        const auto font=CreateFontW(-size,0,0,0,bold?FW_BOLD:FW_NORMAL,FALSE,FALSE,FALSE,DEFAULT_CHARSET,
                                    OUT_DEFAULT_PRECIS,CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,DEFAULT_PITCH,L"Microsoft YaHei UI");
        const auto previous=SelectObject(dc_,font);
        SetTextColor(dc_,ink);
        const auto label=textPath(value).native();
        DrawTextW(dc_,label.c_str(),static_cast<int>(label.size()),&area,align|DT_SINGLELINE|DT_VCENTER|DT_END_ELLIPSIS|DT_NOPREFIX);
        SelectObject(dc_,previous);
        DeleteObject(font);
    }
    void line(int x,int y,int x2,int y2,COLORREF color,int thickness=1) const {
        const auto pen=CreatePen(PS_SOLID,thickness,color);
        const auto old=SelectObject(dc_,pen);
        MoveToEx(dc_,x,y,nullptr);
        LineTo(dc_,x2,y2);
        SelectObject(dc_,old);
        DeleteObject(pen);
    }
    void chart(const Chart& chart,RECT area) const {
        fill(area,theme::white);
        text(chart.title,{area.left+18,area.top+7,area.right-18,area.top+46},22,theme::textColor,true);
        area.left+=18;area.right-=18;area.top+=55;area.bottom-=13;
        if(chart.values.empty()) {
            text("暂无数据",area,19,theme::muted);
            return;
        }
        double max=1;
        for(const auto& [name,value]:chart.values) max=std::max(max,sum(value));
        if(chart.type==ChartType::Line) {
            const auto last=std::max<size_t>(1,chart.values.size()-1);
            const int baseline=area.bottom-25;
            const int top=area.top+8;
            const int left=area.left+35;
            const int right=area.right-24;
            line(left,baseline,right,baseline,theme::border);
            line(left,top,left,baseline,theme::border);
            text(std::format("{:g}",max),{area.left,top-9,left-4,top+9},15,theme::muted,false,DT_RIGHT);
            text("0",{area.left,baseline-8,left-4,baseline+8},15,theme::muted,false,DT_RIGHT);
            int px=left,py=baseline;
            for(size_t i=0;i<chart.values.size();++i) {
                const int x=left+int(static_cast<size_t>(right-left)*i/last);
                const int y=baseline-int((baseline-top)*sum(chart.values[i].second)/max);
                if(i) line(px,py,x,y,theme::primaryBlue,3);
                fill({x-3,y-3,x+4,y+4},theme::primaryBlue);
                if(i==0 || i==last || (i%7==0 && i+3<last))
                    text(chart.values[i].first,{x-25,area.bottom-20,x+25,area.bottom},15,theme::muted,false,DT_CENTER);
                px=x;py=y;
            }
            return;
        }
        if(chart.values.size()==24 && chart.type==ChartType::Bars) {
            const auto width=(area.right-area.left)/24;
            for(size_t i=0;i<24;++i) {
                const int x=area.left+width*int(i);
                const int bar=int((area.bottom-area.top-30)*sum(chart.values[i].second)/max);
                fill({x+2,area.bottom-24-bar,x+width-3,area.bottom-24},theme::primaryBlue);
                if(i%4==0 || i==23) text(chart.values[i].first,{x,area.bottom-23,x+62,area.bottom},15,theme::muted);
            }
            return;
        }
        const auto visible=std::min<size_t>(chart.values.size(),8);
        const auto rowHeight=std::max(18,int(area.bottom-area.top)/int(visible));
        double whole=0;
        for(const auto& item:chart.values) whole+=sum(item.second);
        for(size_t i=0;i<visible;++i) {
            const auto& [label,value]=chart.values[i];
            const int y=area.top+int(i)*rowHeight;
            const auto color=colors[i%std::size(colors)];
            if(chart.type==ChartType::Heat) {
                const auto balance=sum(value)/max;
                const auto shade=RGB(int(235-142*balance),int(242-113*balance),int(251-52*balance));
                fill({area.left,y+2,area.right,y+rowHeight-3},shade);
            }
            const auto labelRight=area.left+std::min(182,int(area.right-area.left)/3);
            text(label,{area.left+4,y,labelRight,y+rowHeight-1},17,theme::textColor);
            int x=labelRight+5;
            const auto bar=std::max(0,int(area.right)-x-88);
            if(chart.type==ChartType::Stacked && value.is_array()) {
                for(size_t j=0;j<value.size();++j) {
                    const int segment=int(bar*sum(value[j])/max);
                    if(segment) fill({x,y+6,x+segment,y+rowHeight-6},colors[j%std::size(colors)]);
                    x+=segment;
                }
            } else if(chart.type!=ChartType::Heat) {
                const auto limit=chart.type==ChartType::Share?std::max(1.,whole):max;
                fill({x,y+6,x+int(bar*sum(value)/limit),y+rowHeight-6},color);
            }
            std::string amount=value.is_array()?std::format("{:.0f}",sum(value)):describe(value);
            if(chart.type==ChartType::Share && whole) amount=std::format("{:.1f}%",100.*sum(value)/whole);
            text(amount,{area.right-84,y,area.right-3,y+rowHeight-1},17,theme::textColor,false,DT_RIGHT);
        }
    }
    void table(const Table& table,RECT area) const {
        fill(area,theme::white);
        text(table.title,{area.left+16,area.top+3,area.right-12,area.top+38},22,theme::textColor,true);
        const size_t visible=std::min<size_t>(table.rows.size(),8);
        const int width=(area.right-area.left-28)/static_cast<int>(table.headings.size());
        const int step=std::min(34,int(area.bottom-area.top-42)/static_cast<int>(visible+1));
        for(size_t c=0;c<table.headings.size();++c) {
            const int x=area.left+14+static_cast<int>(c)*width;
            text(table.headings[c],{x,area.top+40,x+width-6,area.top+40+step},16,theme::blue,true);
            for(size_t r=0;r<visible;++r) {
                const int y=area.top+40+(static_cast<int>(r)+1)*step;
                if(c==0) line(area.left+12,y,area.right-12,y,theme::border);
                text(describe(table.rows[r].at(c)),{x,y,x+width-6,y+step},16,theme::textColor);
            }
        }
    }
    void save(const fs::path& path) const {
        GdiFlush();
        cv::Mat image;
        cv::cvtColor(cv::Mat(2160,3840,CV_8UC4,bits_),image,cv::COLOR_BGRA2BGR);
        writePng(path,image);
    }
private:
    HDC dc_{};
    HBITMAP dib_{};
    HGDIOBJ prior_{};
    void* bits_{};
};

void drawPage(const fs::path& path,const std::string& station,const std::string& month,const Page& page) {
    Poster poster;
    poster.fill({0,0,1920,1080},theme::canvas);
    poster.fill({0,0,1920,110},theme::blue);
    poster.text(station+" · "+page.name,{32,14,1610,96},40,theme::white,true);
    poster.text(month,{1630,14,1885,96},30,theme::white,false,DT_RIGHT);
    const auto width=(1870-int(page.headline.size()-1)*16)/static_cast<int>(page.headline.size());
    for(size_t i=0;i<page.headline.size();++i) {
        const auto& [key,value]=page.headline[i];
        const int x=25+static_cast<int>(i)*(width+16);
        poster.fill({x,132,x+width,244},theme::white);
        poster.text(key,{x+18,142,x+width-16,174},20,theme::muted);
        poster.text(describe(value),{x+18,178,x+width-16,231},32,theme::blue,true);
    }
    const int chartHeight=page.tables.empty()?370:250;
    for(size_t i=0;i<page.charts.size();++i) {
        const int x=(i%2==0)?25:969;
        const int y=265+int(i/2)*(chartHeight+16);
        poster.chart(page.charts[i],{x,y,x+926,y+chartHeight});
    }
    for(size_t i=0;i<page.tables.size();++i) {
        const int x=(i%2==0)?25:969;
        poster.table(page.tables[i],{x,797,x+926,1046});
    }
    poster.text("警情统计 · 月度汇总",{24,1051,1893,1078},16,theme::muted);
    poster.save(path);
}

std::string binary(const fs::path& path) {
    std::ifstream input(path,std::ios::binary);
    if(!input) throw std::runtime_error("无法读取大屏图片。");
    return {std::istreambuf_iterator<char>(input),{}};
}
std::string base64(const std::string& data) {
    DWORD length{};
    if(data.size()>MAXDWORD || !CryptBinaryToStringA(reinterpret_cast<const BYTE*>(data.data()),
        static_cast<DWORD>(data.size()),CRYPT_STRING_BASE64|CRYPT_STRING_NOCRLF,nullptr,&length))
        throw std::runtime_error("无法嵌入大屏图片。");
    std::string result(length,'\0');
    if(!CryptBinaryToStringA(reinterpret_cast<const BYTE*>(data.data()),static_cast<DWORD>(data.size()),
       CRYPT_STRING_BASE64|CRYPT_STRING_NOCRLF,result.data(),&length)) throw std::runtime_error("无法嵌入大屏图片。");
    result.resize(length);
    return result;
}
std::string htmlChart(const Chart& chart) {
    auto out="<article><h2>"+xmlEscape(chart.title)+"</h2>";
    if(chart.values.empty()) return out+"<p>暂无数据</p></article>";
    double max=1;
    for(const auto& [name,value]:chart.values) max=std::max(max,sum(value));
    if(chart.type==ChartType::Line) {
        out+=R"(<svg viewBox="0 0 350 110" role="img" aria-label="走势"><polyline fill="none" stroke="#1f59bf" stroke-width="3" points=")";
        for(size_t i=0;i<chart.values.size();++i)
            out+=std::format("{},{} ",5+340*i/std::max<size_t>(1,chart.values.size()-1),100-int(90*sum(chart.values[i].second)/max));
        out+=R"("/></svg>)";
    } else {
        out+="<ul class=\"bars\">";
        for(size_t i=0;i<std::min<size_t>(chart.values.size(),10);++i) {
            const auto& [label,value]=chart.values[i];
            out+="<li>"+xmlEscape(label)+"<meter min=\"0\" max=\""+std::format("{}",max)+
                "\" value=\""+std::format("{}",sum(value))+"\"></meter>"+std::format("{}",sum(value))+"</li>";
        }
        out+="</ul>";
    }
    out+="<details><summary>查看汇总数据</summary><dl>";
    for(const auto& [label,value]:chart.values) out+="<dt>"+xmlEscape(label)+"</dt><dd>"+xmlEscape(describe(value))+"</dd>";
    return out+"</dl></details></article>";
}

std::string htmlPage(const Page& page,const std::string& png,const std::string& station,const std::string& month) {
    std::string section="<section><header><h1>"+xmlEscape(station)+" · "+xmlEscape(page.name)+"</h1><time>"+month+
        "</time></header><div class=\"cards\">";
    for(const auto& [name,value]:page.headline) section+="<article>"+xmlEscape(name)+"<strong>"+xmlEscape(describe(value))+"</strong></article>";
    section+="</div><div class=\"cards\">";
    for(const auto& chart:page.charts) section+=htmlChart(chart);
    section+="</div><div class=\"cards\">";
    for(const auto& table:page.tables) {
        section+="<article><h2>"+xmlEscape(table.title)+"</h2><table><thead><tr>";
        for(const auto& label:table.headings) section+="<th>"+xmlEscape(label)+"</th>";
        section+="</tr></thead><tbody>";
        for(const auto& line:table.rows) {
            section+="<tr>";
            for(const auto& cell:line) section+="<td>"+xmlEscape(describe(cell))+"</td>";
            section+="</tr>";
        }
        section+="</tbody></table></article>";
    }
    section+="</div><details class=\"poster\"><summary>查看打印版</summary><img alt=\""+xmlEscape(page.name)+
        "\" src=\"data:image/png;base64,"+base64(png)+"\"></details></section>";
    return section;
}

constexpr std::string_view htmlStart=R"(<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>警情月度大屏</title>
<style>
body{margin:0;background:#eff2f6;color:#253140;font:16px system-ui}section{display:none}section.current{display:block}
header{display:flex;justify-content:space-between;align-items:center;padding:8px 24px;background:#1848a4;color:white}
h1{font-size:24px}h2{font-size:16px;margin:0 0 10px}article{padding:12px;background:white;border:1px solid #c9d3df;border-radius:7px;min-width:0}
.cards{display:grid;gap:10px;margin:10px 16px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}
article strong{display:block;font-size:25px;color:#1f59bf;margin-top:5px}.bars{padding:0;list-style:none}
.bars li{display:grid;grid-template-columns:7em 1fr 3em;align-items:center;gap:6px;padding:3px}meter{width:100%}
dl{display:grid;grid-template-columns:1fr auto;gap:3px 10px}dd{margin:0}table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:4px;border-bottom:1px solid #c9d3df}svg,img{width:100%}.poster{margin:8px 16px}
nav{text-align:center}summary,button{cursor:pointer}button{margin:4px;padding:7px 16px;color:white;background:#1f59bf;border:0;border-radius:5px}
</style><main>)";
constexpr std::string_view htmlEnd=R"(</main>
<nav><button type="button" id="back">上一页</button><button type="button" id="pause">暂停</button>
<button type="button" id="next">下一页</button><button type="button" id="screen">全屏</button></nav>
<script>
const pages=[...document.querySelectorAll('section')];let current=0,paused=false;
function show(){pages.forEach((page,i)=>page.classList.toggle('current',i===current))}
function step(delta){current=(current+delta+pages.length)%pages.length;show()}
document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);
document.getElementById('pause').onclick=e=>{paused=!paused;e.target.textContent=paused?'播放':'暂停'};
document.getElementById('screen').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1)});
setInterval(()=>{if(!paused&&!pages[current].querySelector('details[open]'))step(1)},8500);show();
</script></html>)";

void writeDeck(const fs::path& path,const std::vector<std::string>& posters) {
    constexpr std::string_view ns=R"( xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main")";
    constexpr std::string_view group=R"(<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>)";
    const auto node=[&](std::string_view name,std::string_view attributes={}) {return "<p:"+std::string(name)+std::string(ns)+std::string(attributes)+">";};
    constexpr std::string_view content= "application/vnd.openxmlformats-officedocument.presentationml.";
    const auto mime=[&](std::wstring_view name) {return textPath(content).native()+std::wstring(name)+L"+xml";};
    const std::wstring main=L"/ppt/presentation.xml",master=L"/ppt/slideMasters/slideMaster1.xml",layout=L"/ppt/slideLayouts/slideLayout1.xml";
    std::vector<Part> parts;
    std::vector<Relationship> rels={{L"",main,L"rId1",L"officeDocument"},{main,master,L"rMaster",L"slideMaster"},
                                     {master,layout,L"rLayout",L"slideLayout"},{layout,master,L"rMaster",L"slideMaster"}};
    parts.push_back({master,mime(L"slideMaster"),node("sldMaster")+
        "<p:cSld><p:spTree>"+std::string(group)+R"(</p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rLayout"/></p:sldLayoutIdLst></p:sldMaster>)"});
    parts.push_back({layout,mime(L"slideLayout"),node("sldLayout"," type=\"blank\" preserve=\"1\"")+
        "<p:cSld name=\"Blank\"><p:spTree>"+std::string(group)+
        "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"});
    std::string deck=node("presentation")+R"(<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rMaster"/></p:sldMasterIdLst><p:sldIdLst>)";
    for(size_t i=0;i<posters.size();++i) {
        const auto number=std::to_wstring(i+1);
        const std::wstring slide=L"/ppt/slides/slide"+number+L".xml";
        const std::wstring image=L"/ppt/media/image"+number+L".png";
        deck+="<p:sldId id=\""+std::to_string(256+i)+"\" r:id=\"slide"+std::to_string(i+1)+"\"/>";
        rels.push_back({main,slide,L"slide"+number,L"slide"});
        rels.push_back({slide,image,L"rImage",L"image"});
        rels.push_back({slide,layout,L"rLayout",L"slideLayout"});
        parts.push_back({image,L"image/png",posters[i]});
        parts.push_back({slide,mime(L"slide"),node("sld")+"<p:cSld><p:spTree>"+std::string(group)+
            R"(<p:pic><p:nvPicPr><p:cNvPr id="2" name="Dashboard"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rImage"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="12192000" cy="6858000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>)"});
    }
    deck+=R"(</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>)";
    parts.push_back({main,mime(L"presentation.main"),std::move(deck)});
    writePackage(path,parts,rels);
}

}

const Strings& dashboardPages() {
    static const Strings names={"总览","警区对比","为民服务"};
    return names;
}

void exportAnalysis(const fs::path& target,const Analysis& analysis) {
    safeExport(target,analysis.summary.value("sources",Strings{}));
    ExportSheet overview{"统计概览",{Json::array({"指标","数值"})}};
    ExportSheet all{"分类明细",{details}},officers{"各民警归属",{Json::array({"警区","社区民警","警情数"})}};
    ExportSheet review{"待人工复核",{details}},suggestions{"建议确认地址",{details}},unknown{"完全未识别地址",{details}};
    std::map<std::pair<std::string,std::string>,size_t> assignments;
    Counts statuses;
    size_t reviewCount=0;
    const auto counts=categoryCounts(analysis.rows);
    for(const auto& type:statisticsFields()) overview.rows.push_back(Json::array({type,counts.at(type)}));
    for(const auto& record:analysis.rows) {
        const auto line=detail(record);
        const auto status=get(record,"地址状态");
        ++statuses[status];
        if(record.value("待复核",false)) {
            review.rows.push_back(line);
            ++reviewCount;
        }
        if(status=="建议确认") suggestions.rows.push_back(line);
        if(status=="未识别") unknown.rows.push_back(line);
        if(!get(record,"警区").empty()) ++assignments[{get(record,"警区"),get(record,"社区民警")}];
        all.rows.push_back(line);
    }
    overview.rows.push_back(Json::array({"待复核",reviewCount}));
    for(const auto status:{"自动确认","已人工确认","建议确认","未识别"})
        overview.rows.push_back(Json::array({status,statuses[status]}));
    overview.rows.push_back(Json::array({"合并重复",analysis.summary.value("duplicate",size_t{})}));
    overview.rows.push_back(Json::array({"合并更新",analysis.summary.value("updated",size_t{})}));
    for(const auto& [owner,total]:assignments) officers.rows.push_back(Json::array({owner.first,owner.second,total}));
    writeWorkbook(localPath(target),{std::move(overview),std::move(all),std::move(officers),std::move(review),
                                     std::move(suggestions),std::move(unknown)});
}

void exportStatistics(const fs::path& target,const Statistics& stats,const Strings& sources) {
    safeExport(target,sources);
    Json headings=Json::array({"警区／单位","社区民警"});
    for(const auto& category:statisticsFields()) for(const auto period:periods) headings.push_back(category+"_"+period);
    ExportSheet office{"全所汇总表",{headings}},officers{"各民警表",{headings}};
    for(size_t i=0;i<stats.rows.size();++i) {
        const auto& source=stats.rows[i];
        Json row=Json::array({source[0],source[1]});
        for(const auto& category:statisticsFields()) for(const auto& value:statisticValues(source,category,stats.manual))
            row.push_back(value);
        (i==0?office:officers).rows.push_back(std::move(row));
    }
    writeWorkbook(localPath(target),{std::move(office),std::move(officers)});
}

Dashboard exportDashboard(const fs::path& folder,const std::string& station,const std::string& month,
                          const std::atomic<bool>& cancel,const Progress& progress) {
    if(trim(station).empty()) throw std::invalid_argument("请填写单位名称。");
    if(month.size()!=7 || month[4]!='-') throw std::invalid_argument("月份格式为 YYYY-MM。");
    const auto root=localPath(folder);
    fs::create_directories(root);
    const auto stage=root/(L"~"+textPath(newId()).native());
    fs::create_directory(stage);
    Dashboard result;
    try {
        const auto pages=pagesFor(month);
        std::string html(htmlStart);
        std::vector<std::string> posters;
        for(size_t i=0;i<pages.size();++i) {
            if(cancel) throw std::runtime_error("操作已取消。");
            progress("渲染平安大屏 · "+pages[i].name,20+int(i)*18);
            const auto name=textPath("大屏_第"+std::to_string(i+1)+"页_"+pages[i].name+".png");
            result.images[i]=root/name;
            drawPage(stage/name,station,month,pages[i]);
            posters.push_back(binary(stage/name));
            html+=htmlPage(pages[i],posters.back(),station,month);
        }
        result.deck=root/L"平安大屏_三页.pptx";
        result.html=root/L"平安大屏_轮播.html";
        progress("写入 PowerPoint 和离线 HTML",80);
        writeDeck(stage/result.deck.filename(),posters);
        {
            std::ofstream output(stage/result.html.filename(),std::ios::binary);
            output.exceptions(std::ios::badbit|std::ios::failbit);
            output<<html<<htmlEnd;
        }
        if(cancel) throw std::runtime_error("操作已取消。");
        std::array<fs::path,5> destinations={result.images[0],result.images[1],result.images[2],result.deck,result.html};
        for(const auto& destination:destinations) {
            if(!MoveFileExW((stage/destination.filename()).c_str(),destination.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
                throw std::runtime_error("无法保存大屏输出，请关闭正在使用的导出文件。");
        }
        fs::remove(stage);
        remember("station",station);
        progress("已生成平安大屏",100);
        return result;
    } catch(...) {
        std::error_code ignored;
        if(fs::is_directory(stage,ignored)) {
            for(const auto& item:fs::directory_iterator(stage,ignored)) fs::remove(item.path(),ignored);
            fs::remove(stage,ignored);
        }
        throw;
    }
}

}
