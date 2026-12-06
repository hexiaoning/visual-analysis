#include "incident_service.h"
#include "local_images.h"

#include <Windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <regex>
#include <set>

namespace visual::incident {
namespace {

namespace fs=std::filesystem;
struct Column { std::string name; Strings aliases; };
const std::vector<Column> columns={
    {"接警单编号",{"接警单编号","报警编号","警情编号","事件单编号","受理单编号","案件编号","编号"}},
    {"报警时间",{"报警时间","接警时间","发案时间","出警时间","报警日期","接报时间","时间"}},
    {"警情地址",{"接警单警情地址","警情地址","事发地址","案发地址","报警地址","发生地点","地址","地点"}},
    {"事件详情",{"事件详情","警情内容","报警内容","简要案情","警情详情","报警详情","案情","描述"}},
    {"警情类别",{"接警单警情类别","警情类别","案件类型","类别","分类"}},
    {"报警类别",{"报警类别"}}, {"报警类型",{"报警类型","报警方式","接警方式"}},
    {"报警子类",{"报警子类","警情子类","事件子类"}}, {"报警细类",{"报警细类","警情细类","事件细类"}},
    {"反馈内容",{"反馈内容","反馈","处警反馈","接处警反馈"}}, {"处理结果",{"处理结果","处置结果","出警结果"}},
    {"联系电话",{"联系电话","报警电话","来电号码","电话"}}
};
const Strings theftDetails={"入室盗窃","盗窃车内财物","扒窃"};
const Strings specialist={"涉手机","电动车电瓶","盗窃车内财物"};
constexpr char reconfirm[]="分类候选或冲突证据有变化，需重新确认。";
constexpr char schema[]=R"sql(
CREATE TABLE IF NOT EXISTS incidents(incident_key TEXT PRIMARY KEY, alarm_time TEXT NOT NULL, revision TEXT NOT NULL, payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS incident_alarm_time ON incidents(alarm_time);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS corrections(incident_key TEXT NOT NULL, revision TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY(incident_key, revision));
CREATE TABLE IF NOT EXISTS address_aliases(address TEXT PRIMARY KEY, zone TEXT NOT NULL, officer TEXT NOT NULL);
)sql";

class Ledger : public Database {
public:
    Ledger():Database(home()/"incidents.sqlite3") {script(schema);}
};

bool contains(const Strings& values,const std::string& text) {return std::ranges::find(values,text)!=values.end();}
std::string value(const Json& row,const std::string& name) {
    const auto found=row.find(name);
    return found==row.end()?std::string{}:describe(*found);
}
std::string plain(std::string_view text) {
    std::wstring name=textPath(text).native();
    std::erase_if(name,[](wchar_t ch) {
        return std::wstring_view(L" \t\r\n\u00a0_：:()（）·\u3000").find(ch)!=std::wstring_view::npos;
    });
    if(!name.empty()) CharLowerBuffW(name.data(),static_cast<DWORD>(name.size()));
    return utf8(name);
}
void ready(const std::atomic<bool>& cancel) {
    if(cancel) throw std::runtime_error("操作已取消。");
}
std::string hash(const std::string& text) {
    std::array<unsigned char,32> digest{};
    if(text.size()>ULONG_MAX || BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,
       reinterpret_cast<PUCHAR>(const_cast<char*>(text.data())),static_cast<ULONG>(text.size()),
       digest.data(),static_cast<ULONG>(digest.size()))<0) throw std::runtime_error("无法计算警情记录校验值。");
    std::string output;
    output.reserve(digest.size()*2);
    for(const auto byte:digest) {
        output+="0123456789abcdef"[byte>>4];
        output+="0123456789abcdef"[byte&15];
    }
    return output;
}
std::string arrayEncoding(const Json& values) {
    std::string result="[";
    for(size_t i=0;i<values.size();++i) {
        if(i) result+=", ";
        result+=values[i].is_array()?arrayEncoding(values[i]):values[i].dump();
    }
    return result+"]";
}
void keys(Json& record) {
    const auto identifier=value(record,"接警单编号");
    record["记录键"]=identifier.empty()?"row:"+hash(value(record,"源文件")+"|"+value(record,"源工作表")+"|"+value(record,"源行号")):
        "id:"+identifier;
    Json evidence=Json::array();
    for(const auto name:{"事件详情","警情类别","报警类别","报警类型","报警子类","报警细类","反馈内容","处理结果"})
        evidence.push_back(value(record,name));
    record["版本"]=hash(arrayEncoding(evidence));
}
std::string signature(const Json& row) {
    Json evidence=Json::array();
    for(const auto name:{"分类标签","命中依据","冲突证据"}) {
        auto lines=row.value(name,Strings{});
        if(std::string_view(name)=="冲突证据") std::erase(lines,reconfirm);
        std::ranges::sort(lines);
        evidence.push_back(std::move(lines));
    }
    return hash(arrayEncoding(evidence));
}
void applyReview(Json& row,const std::string& mode,const std::string& category) {
    if(mode=="exclude") {
        row["案类"]="其他";
        row["分类标签"]=Strings{};
        row["专项标签"]=Strings{};
        row["人工处理"]="人工排除";
    } else if(mode=="rejudge") {
        if(category!="其他" && !contains(caseCategories(),category)) throw std::invalid_argument("请选择有效的案类。");
        Strings labels;
        if(category!="其他") labels.push_back(category);
        if(contains(theftDetails,category) || category=="电动车电瓶") labels.emplace_back("盗窃");
        const auto primary=value(row,"案类");
        if(category=="涉手机" && (primary=="盗窃" || primary=="双抢" || contains(theftDetails,primary))) {
            labels.push_back(primary);
            if(contains(theftDetails,primary)) labels.emplace_back("盗窃");
        }
        row["案类"]=primaryCategory(labels);
        row["分类标签"]=labels;
        std::erase_if(labels,[](const auto& name){return !contains(specialist,name);});
        row["专项标签"]=labels;
        row["人工处理"]="人工改判为 "+category;
    } else if(mode=="confirm") row["人工处理"]="人工确认";
    else throw std::invalid_argument("无效的复核操作。");
    row["待复核"]=false;
}

using Mapping=std::map<std::string,size_t>;
struct Header { size_t sheet{},row{}; Mapping fields; int score=-1; };
Mapping mapColumns(const SheetRow& row,const Json& overrides) {
    Mapping result;
    std::set<size_t> used;
    std::map<size_t,std::string> names;
    for(const auto& cell:row.cells) names.emplace(cell.column,plain(cell.value));
    for(const auto& column:columns) {
        Strings options=column.aliases;
        if(overrides.contains(column.name)) options.insert(options.begin(),value(overrides,column.name));
        for(const auto& option:options) {
            if(option.empty()) continue;
            const auto normalized=plain(option);
            const auto found=std::ranges::find_if(names,[&](const auto& name){return name.second==normalized;});
            if(found!=names.end() && !used.contains(found->first)) {
                result[column.name]=found->first;
                used.insert(found->first);
                break;
            }
        }
    }
    for(const auto& column:columns) {
        if(result.contains(column.name)) continue;
        std::pair<size_t,size_t> best{};
        for(const auto& [idx,name]:names) {
            if(used.contains(idx)) continue;
            for(const auto& alias:column.aliases) {
                const auto keyword=plain(alias);
                if(name.find(keyword)!=name.npos) best=std::max(best,std::pair{keyword.size(),idx});
            }
        }
        if(best.first) {
            result[column.name]=best.second;
            used.insert(best.second);
        }
    }
    return result;
}
Header findHeader(const std::vector<Sheet>& sheets,const Json& overrides) {
    Header best;
    for(size_t i=0;i<sheets.size();++i) {
        const auto& sheet=sheets[i];
        for(const auto& row:sheet.rows) {
            if(row.number>24) break;
            auto fields=mapColumns(row,overrides);
            const int anchors=int(fields.contains("接警单编号"))+int(fields.contains("报警时间"))+
                int(fields.contains("警情地址"));
            const bool relevant=fields.contains("事件详情") || fields.contains("警情类别") || fields.contains("报警类别") ||
                fields.contains("报警细类") || fields.contains("报警子类") || fields.contains("反馈内容") || fields.contains("处理结果");
            int exact=0;
            bool description=false;
            for(const auto& column:columns) {
                const auto found=fields.find(column.name);
                if(found==fields.end()) continue;
                const auto header=plain(cellAt(row,found->second).value);
                const bool alias=std::ranges::any_of(column.aliases,[&](const auto& text){return header==plain(text);});
                if(column.name=="事件详情") description=alias;
                if(alias || (overrides.contains(column.name) && header==plain(value(overrides,column.name)))) ++exact;
            }
            if(!(anchors && relevant) && !description) continue;
            const int score=2*anchors+exact+static_cast<int>(fields.size());
            if(score>best.score || (score==best.score && row.number<best.row))
                best={i,row.number,std::move(fields),score};
        }
    }
    return best;
}

std::string identifier(const Cell& cell) {
    auto text=trim(cell.value);
    if(!cell.numeric || text.empty()) return text;
    double raw{};
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),raw);
    if(parsed.ec!=std::errc{} || parsed.ptr!=text.data()+text.size() || !std::isfinite(raw) || std::floor(raw)!=raw) return text;
    text=std::format("{:.0f}",raw);
    const auto format=std::string_view(cell.format).substr(0,cell.format.find(';'));
    if(!format.empty() && format.find_first_not_of('0')==format.npos && format.size()>text.size()) {
        text.insert(text.starts_with('-')?1:0,format.size()-text.size(),'0');
    }
    return text;
}
std::pair<Records,std::string> readDispatch(const fs::path& path,const Json& overrides,const std::atomic<bool>& cancel) {
    const auto source=localPath(path);
    const auto sheets=readWorkbook(source,cancel);
    ready(cancel);
    const auto header=findHeader(sheets,overrides);
    if(header.score<0) throw std::invalid_argument(pathText(source.filename())+" 中未找到可识别的警情表头。");
    const auto& sheet=sheets.at(header.sheet);
    Records records;
    for(const auto& line:sheet.rows) {
        ready(cancel);
        if(line.number<=header.row) continue;
        Json row=Json::object();
        for(const auto& name:caseFields()) {
            const auto col=header.fields.find(name);
            if(col==header.fields.end()) {
                row[name]="";
                continue;
            }
            const auto& cell=cellAt(line,col->second);
            if(name=="接警单编号") row[name]=identifier(cell);
            else if(name=="报警时间") row[name]=normalizeTime(cell.value,cell.numeric,sheet.date1904);
            else row[name]=trim(cell.value);
        }
        if(value(row,"警情类别").empty()) row["警情类别"]=row["报警类别"];
        row["源文件"]=pathText(source);
        row["源工作表"]=sheet.name;
        row["源行号"]=line.number;
        keys(row);
        records.push_back(std::move(row));
    }
    auto report=std::format("{} / {}，第 {} 行表头，{} 条",pathText(source.filename()),sheet.name,header.row,records.size());
    return {std::move(records),std::move(report)};
}

using Owner=std::pair<std::string,std::string>;
void markAddress(Json& row,const Owner& owner={},const std::string& status="未识别",const std::string& method={},double score=0) {
    row["警区"]=owner.first;
    row["社区民警"]=owner.second;
    row["地址状态"]=status;
    row["匹配方式"]=method;
    row["匹配置信度"]=score;
}

double similarity(std::wstring_view first,std::wstring_view second) {
    // Ratcliff/Obershelp matching, the same similarity used for address suggestions.
    size_t matches=0;
    std::vector<std::pair<std::wstring_view,std::wstring_view>> queue{{first,second}};
    while(!queue.empty()) {
        const auto [a,b]=queue.back();
        queue.pop_back();
        if(a.empty() || b.empty()) continue;
        std::vector<size_t> lengths(b.size()+1);
        size_t best=0,endA=0,endB=0;
        for(size_t i=0;i<a.size();++i) {
            size_t previous=0;
            for(size_t j=0;j<b.size();++j) {
                const auto length=a[i]==b[j]?previous+1:0;
                previous=lengths[j+1];
                lengths[j+1]=length;
                if(length>best) {best=length;endA=i+1;endB=j+1;}
            }
        }
        if(best) {
            matches+=best;
            queue.emplace_back(a.substr(0,endA-best),b.substr(0,endB-best));
            queue.emplace_back(a.substr(endA),b.substr(endB));
        }
    }
    return 2.*static_cast<double>(matches)/static_cast<double>(first.size()+second.size());
}

class Jurisdiction {
public:
    Jurisdiction(Ledger& db,const std::vector<Territory>& territories) {
        for(const auto& row:db.query("SELECT address,zone,officer FROM address_aliases"))
            aliases_[value(row,"address")]={value(row,"zone"),value(row,"officer")};
        std::map<std::string,std::set<Owner>> grouped;
        const std::wregex separator(L"[、；;\r\n]+");
        for(const auto& entry:territories) {
            officers_[entry.zone].insert(entry.officer);
            const auto locations=textPath(entry.places).native();
            for(std::wsregex_token_iterator pos(locations.begin(),locations.end(),separator,-1),end;pos!=end;++pos) {
                const auto place=plain(utf8(pos->str()));
                if(!place.empty()) grouped[place].emplace(entry.zone,entry.officer);
            }
        }
        for(const auto& [location,owners]:grouped) if(owners.size()==1) places_[location]=*owners.begin();
    }

    Json officers() const {return officers_;}

    void match(Json& row) const {
        markAddress(row);
        const auto address=plain(value(row,"警情地址"));
        if(address.empty()) return;
        if(const auto found=aliases_.find(address); found!=aliases_.end()) {
            markAddress(row,found->second,"自动确认","记忆别名",1);
            return;
        }
        if(const auto found=places_.find(address); found!=places_.end()) {
            markAddress(row,found->second,"自动确认","精确匹配",1);
            return;
        }
        std::set<Owner> options;
        size_t width=0;
        for(const auto& [place,owner]:places_) {
            const auto length=textPath(place).native().size();
            if(length<3 || length<width || address.find(place)==address.npos) continue;
            if(length>width) options.clear();
            options.insert(owner);
            width=length;
        }
        if(options.size()==1) {
            markAddress(row,*options.begin(),"建议确认","地址包含",.92);
            return;
        }
        const auto target=textPath(address).native();
        if(target.size()>512) return;
        double best=0;
        std::vector<std::pair<double,Owner>> rated;
        for(const auto& [place,owner]:places_) {
            const auto label=textPath(place).native();
            const auto larger=std::max(target.size(),label.size());
            if(larger>512 || 2*(larger-std::min(target.size(),label.size()))>=larger) continue;
            const auto rank=similarity(target,label);
            best=std::max(best,rank);
            rated.emplace_back(rank,owner);
        }
        if(best<.76) return;
        options.clear();
        for(const auto& [rank,owner]:rated) if(rank>=best-.025) options.insert(owner);
        if(options.size()==1) markAddress(row,*options.begin(),"建议确认","地址近似",std::round(best*1000)/1000);
    }
private:
    std::map<std::string,Owner> aliases_,places_;
    std::map<std::string,std::set<std::string>> officers_;
};

std::string stripPrefix(std::string text,const Strings& prefixes) {
    for(;;) {
        const auto found=std::ranges::find_if(prefixes,[&](const auto& prefix){return !prefix.empty() && text.starts_with(prefix);});
        if(found==prefixes.end()) return text;
        const auto tail=textPath(text.substr(found->size())).native();
        const auto first=tail.find_first_not_of(L" ：:，,");
        text=first==tail.npos?std::string{}:utf8(std::wstring_view(tail).substr(first));
    }
}
Strings prefixIdeas(const Records& rows,const Strings& known) {
    static const std::wregex format(LR"(^([^：:\d]{3,20}[局所队站])\s*[：:])");
    std::map<std::string,size_t> counts;
    for(const auto& row:rows) {
        std::set<std::string> out;
        for(const auto name:{"警情地址","事件详情"}) {
            const auto text=textPath(value(row,name)).native();
            std::wsmatch match;
            if(std::regex_search(text,match,format)) out.insert(utf8(match[1].str()));
        }
        for(const auto& item:out) ++counts[item];
    }
    Strings result;
    for(const auto& [name,count]:counts)
        if(count>=3 && count*4>=rows.size() && !contains(known,name)) result.push_back(name);
    std::ranges::stable_sort(result,[&](const auto& a,const auto& b){return counts.at(a)>counts.at(b);});
    return result;
}
Records payloads(const Json& data) {
    Records rows;
    rows.reserve(data.size());
    for(const auto& record:data) rows.push_back(Json::parse(value(record,"payload")));
    return rows;
}
void save(Ledger& ledger,const Json& row) {
    ledger.query("INSERT OR REPLACE INTO incidents VALUES(?,?,?,?)",
                 {row.at("记录键"),row.at("报警时间"),row.at("版本"),row.dump()});
}
std::chrono::sys_days priorYear(std::chrono::sys_days day) {
    using namespace std::chrono;
    auto date=year_month_day(day)-years(1);
    if(!date.ok()) date=year_month_day(date.year(),date.month(),std::chrono::day(28));
    return sys_days(date);
}
std::string rate(const Json& now,const Json& previous) {
    if(!now.is_number() || !previous.is_number()) return {};
    const auto base=previous.get<double>(),current=now.get<double>();
    if(base==0.) return current==0.?"持平":"新增";
    return std::format("{:+.1f}%",100.*(current-base)/base);
}

}

fs::path home() {
    if(const auto explicitHome=environment(L"VISUAL_ANALYSIS_INCIDENT_HOME"); !explicitHome.empty()) return fs::path(explicitHome);
    auto base=environment(L"LOCALAPPDATA");
    if(base.empty()) base=environment(L"USERPROFILE");
    if(base.empty()) throw std::runtime_error("无法定位本机警情数据目录。");
    return fs::path(base)/L"VisualAnalysis"/L"IncidentScreening";
}

const Strings& caseFields() {
    static const auto fields=[] {
        Strings result;
        for(const auto& item:columns) result.push_back(item.name);
        return result;
    }();
    return fields;
}
const Strings& statisticsFields() {
    static const auto fields=[] {
        auto result=caseCategories();
        result.insert(result.begin(),"总警情");
        result.emplace_back("其他");
        return result;
    }();
    return fields;
}
const Strings& serviceFields() {
    static const Strings fields={"破案数","抓获数","追回电动车电瓶数","挽损金额","调解数","反诈宣传场次","锦旗数"};
    return fields;
}
std::string localDate() {
    SYSTEMTIME time{};
    GetLocalTime(&time);
    return std::format("{:04}-{:02}-{:02}",time.wYear,time.wMonth,time.wDay);
}
std::chrono::sys_days parseDay(const std::string& text) {
    using namespace std::chrono;
    if(text.size()!=10 || normalizeTime(text).empty()) throw std::invalid_argument("请输入 YYYY-MM-DD 格式的有效日期。");
    return sys_days{year(std::stoi(text.substr(0,4)))/unsigned(std::stoi(text.substr(5,2)))/unsigned(std::stoi(text.substr(8,2)))};
}
std::string dateText(std::chrono::sys_days day) {
    const std::chrono::year_month_day date(day);
    return std::format("{:04}-{:02}-{:02}",int(date.year()),unsigned(date.month()),unsigned(date.day()));
}
std::string describe(const Json& value) {
    if(value.is_string()) return value.get<std::string>();
    if(value.is_boolean()) return value.get<bool>()?"是":"否";
    if(value.is_number()) return value.dump();
    if(value.is_array()) {
        std::string result;
        for(const auto& item:value) {
            if(!result.empty()) result+="；";
            result+=describe(item);
        }
        return result;
    }
    return {};
}

Json categoryCounts(const Records& rows) {
    Json counts=Json::object();
    for(const auto& category:statisticsFields()) counts[category]=0;
    counts["总警情"]=rows.size();
    for(const auto& row:rows) {
        auto primary=value(row,"案类");
        if(primary.empty() || !counts.contains(primary)) primary="其他";
        const auto specialistTags=row.value("专项标签",Strings{});
        std::set<std::string> labels(specialistTags.begin(),specialistTags.end());
        labels.insert(primary);
        if(contains(theftDetails,primary)) labels.insert("盗窃");
        for(const auto& name:labels) if(counts.contains(name)) counts[name]=counts[name].get<size_t>()+1;
    }
    return counts;
}

Json setting(const std::string& key,Json fallback) {
    Ledger ledger;
    const auto rows=ledger.query("SELECT value FROM settings WHERE key=?",{key});
    return rows.empty()?std::move(fallback):Json::parse(value(rows.front(),"value"));
}
void remember(const std::string& key,const Json& value) {
    Ledger ledger;
    ledger.query("INSERT OR REPLACE INTO settings VALUES(?,?)",{key,value.dump()});
}
Records query(const Period& period) {
    Ledger ledger;
    return payloads(ledger.query("SELECT payload FROM incidents WHERE alarm_time BETWEEN ? AND ? ORDER BY alarm_time",
                                 {period[0]+" 00:00:00",period[1]+" 23:59:59"}));
}
std::vector<Territory> readTerritories(const fs::path& name,const std::atomic<bool>& cancel) {
    const auto sheets=readWorkbook(localPath(name),cancel);
    ready(cancel);
    const std::array<Strings,3> aliases={{{"警区","责任区","警区名称"},{"姓名","社区民警","民警"},{"管辖区域","辖区","地址","小区"}}};
    for(const auto& sheet:sheets) {
        for(size_t i=0;i<sheet.rows.size() && sheet.rows[i].number<=24;++i) {
            std::array<std::optional<size_t>,3> mapping{};
            for(const auto& cell:sheet.rows[i].cells) {
                for(size_t col=0;col<aliases.size();++col) if(contains(aliases[col],plain(cell.value))) mapping[col]=cell.column;
            }
            if(std::ranges::any_of(mapping,[](const auto& item){return !item;})) continue;
            std::vector<Territory> rows;
            for(size_t r=i+1;r<sheet.rows.size();++r) {
                const auto& line=sheet.rows[r];
                Territory entry{trim(cellAt(line,*mapping[0]).value),trim(cellAt(line,*mapping[1]).value),trim(cellAt(line,*mapping[2]).value)};
                if(!entry.zone.empty() && !entry.officer.empty() && !entry.places.empty()) rows.push_back(std::move(entry));
            }
            if(!rows.empty()) return rows;
        }
    }
    throw std::invalid_argument("辖区表须包含警区、民警姓名、管辖区域三列，并至少有一条有效记录。");
}
Strings workbookColumns(const fs::path& source,const std::atomic<bool>& cancel) {
    const auto sheets=readWorkbook(localPath(source),cancel);
    ready(cancel);
    const auto header=findHeader(sheets,Json::object());
    Strings result;
    if(header.score>=0) {
        const auto& rows=sheets[header.sheet].rows;
        const auto line=std::ranges::find(rows,header.row,&SheetRow::number);
        for(const auto& cell:line->cells) if(!cell.value.empty()) result.push_back(cell.value);
    } else {
        for(const auto& sheet:sheets) for(const auto& row:sheet.rows) {
            if(row.number>24) break;
            for(const auto& cell:row.cells) if(!contains(result,cell.value)) result.push_back(cell.value);
        }
    }
    return result;
}

Analysis analyze(const std::vector<fs::path>& files,const std::vector<Territory>& territories,
                 const Json& mapping,const std::atomic<bool>& cancel,const Progress& progress) {
    Analysis result;
    auto& rows=result.rows;
    Strings sources,reports;
    size_t duplicate=0,updated=0,created=0;
    std::map<std::string,size_t> seen;
    for(size_t i=0;i<files.size();++i) {
        ready(cancel);
        progress(std::format("读取文件 {} / {}",i+1,files.size()),8+int(20*(i+1)/files.size()));
        auto [records,report]=readDispatch(files[i],mapping,cancel);
        sources.push_back(pathText(localPath(files[i])));
        reports.push_back(std::move(report));
        for(auto& row:records) {
            const auto key=value(row,"记录键");
            const auto [found,newRow]=seen.emplace(key,rows.size());
            if(newRow) rows.push_back(std::move(row));
            else {
                auto& previous=rows[found->second];
                for(const auto& name:caseFields()) if(value(row,name).empty()) row[name]=previous[name];
                keys(row);
                ++duplicate;
                updated+=value(row,"版本")!=value(previous,"版本") || value(row,"警情地址")!=value(previous,"警情地址");
                previous=std::move(row);
            }
        }
    }
    if(rows.empty()) throw std::invalid_argument("选中的文件没有可分析的警情。");
    auto prefixes=setting("prefixes",Strings{}).get<Strings>();
    for(const auto* prefix:{"高新分局：","高新分局:","接警员补充","警务平台转办"}) if(!contains(prefixes,prefix)) prefixes.emplace_back(prefix);
    std::ranges::stable_sort(prefixes,[](const auto& a,const auto& b){return a.size()>b.size();});

    Ledger ledger;
    Transaction transaction(ledger);
    Jurisdiction jurisdiction(ledger,territories);
    for(auto& row:rows) {
        ready(cancel);
        if(value(row,"接警单编号").empty()) continue;
        const auto existing=ledger.query("SELECT payload FROM incidents WHERE incident_key=?",{row["记录键"]});
        if(existing.empty()) continue;
        const auto previous=Json::parse(value(existing.front(),"payload"));
        for(const auto& name:caseFields()) if(value(row,name).empty() && previous.contains(name)) row[name]=previous.at(name);
        keys(row);
    }
    const auto suggestions=prefixIdeas(rows,prefixes);
    progress("分类并核对处置证据",40);
    for(size_t i=0;i<rows.size();++i) {
        ready(cancel);
        auto& row=rows[i];
        row["事件详情"]=stripPrefix(value(row,"事件详情"),prefixes);
        row["警情地址"]=stripPrefix(value(row,"警情地址"),prefixes);
        auto resultClass=classify(row);
        row["案类"]=primaryCategory(resultClass.categories);
        row["分类标签"]=resultClass.categories;
        std::erase_if(resultClass.categories,[](const auto& name){return !contains(specialist,name);});
        row["专项标签"]=std::move(resultClass.categories);
        row["待复核"]=resultClass.review;
        row["命中依据"]=std::move(resultClass.evidence);
        row["冲突证据"]=std::move(resultClass.conflicts);
        row["人工处理"]="";
        jurisdiction.match(row);
        const auto decisions=ledger.query("SELECT kind,value FROM corrections WHERE incident_key=? AND revision=?",{
            row["记录键"],row["版本"]});
        if(!decisions.empty()) {
            const auto mode=value(decisions.front(),"kind");
            const auto correction=value(decisions.front(),"value");
            if(mode=="confirm" && correction!=signature(row)) {
                row["待复核"]=true;
                row["冲突证据"].push_back(reconfirm);
            } else applyReview(row,mode,correction);
        }
        created+=ledger.query("SELECT 1 FROM incidents WHERE incident_key=?",{row["记录键"]}).empty();
        save(ledger,row);
        if((i+1)%250==0) progress(std::format("已核对 {} / {} 条警情",i+1,rows.size()),40+int(50*(i+1)/rows.size()));
    }
    ready(cancel);
    transaction.commit();
    result.summary={{"duplicate",duplicate},{"updated",updated},{"created",created},{"refreshed",rows.size()-created},
                    {"sources",sources},{"reports",reports},{"prefixes",suggestions},{"officers",jurisdiction.officers()}};
    progress("分析完成",100);
    return result;
}

void review(Records& rows,const std::vector<size_t>& indices,const std::string& mode,const std::string& category) {
    Ledger ledger;
    Transaction transaction(ledger);
    Records changes;
    for(const auto index:indices) {
        auto row=rows.at(index);
        const auto original=mode=="confirm"?signature(row):category;
        applyReview(row,mode,category);
        ledger.query("UPDATE incidents SET payload=? WHERE incident_key=? AND revision=?",
                     {row.dump(),row.at("记录键"),row.at("版本")});
        if(!ledger.changes()) throw std::runtime_error("警情已被更新，请重新分析后复核。");
        ledger.query("INSERT OR REPLACE INTO corrections VALUES(?,?,?,?)",
                     {row.at("记录键"),row.at("版本"),mode,original});
        changes.push_back(std::move(row));
    }
    transaction.commit();
    for(size_t i=0;i<indices.size();++i) rows.at(indices[i])=std::move(changes[i]);
}

void assign(Records& rows,const std::vector<size_t>& indices,const std::string& zone,const std::string& officer) {
    std::map<std::string,Owner> assignments;
    for(const auto index:indices) {
        const auto& row=rows.at(index);
        const auto address=plain(value(row,"警情地址"));
        const Owner owner=zone.empty()?Owner{value(row,"警区"),value(row,"社区民警")}:Owner{zone,officer};
        if(address.empty() || owner.first.empty() || owner.second.empty())
            throw std::invalid_argument("请选择有地址、警区及民警姓名的警情。");
        assignments[address]=owner;
    }
    if(assignments.empty()) return;
    Ledger ledger;
    Transaction transaction(ledger);
    for(const auto& [address,owner]:assignments)
        ledger.query("INSERT OR REPLACE INTO address_aliases VALUES(?,?,?)",{address,owner.first,owner.second});
    for(auto& record:payloads(ledger.query("SELECT payload FROM incidents"))) {
        const auto found=assignments.find(plain(value(record,"警情地址")));
        if(found==assignments.end()) continue;
        markAddress(record,found->second,"已人工确认","记忆别名",1);
        ledger.query("UPDATE incidents SET payload=? WHERE incident_key=?",{record.dump(),record.at("记录键")});
    }
    transaction.commit();
    for(auto& row:rows) {
        const auto found=assignments.find(plain(value(row,"警情地址")));
        if(found!=assignments.end()) markAddress(row,found->second,"已人工确认","记忆别名",1);
    }
}

std::string statisticsKey(const Period& period) {return "stats:"+period[0]+":"+period[1]+":";}
std::string statisticKey(const Json& row,const std::string& category,size_t period) {
    return describe(row.at(0))+"\t"+describe(row.at(1))+"\t"+category+"\t"+std::to_string(period);
}
Json statisticValues(const Json& row,const std::string& category,const Json& manual) {
    Json output=Json::array();
    for(size_t i=0;i<3;++i) {
        const auto& counts=row.at(i+2);
        const auto key=statisticKey(row,category,i);
        output.push_back(counts.is_object()?counts.value(category,Json(0)):manual.value(key,Json{}));
    }
    output.push_back(rate(output[0],output[1]));
    output.push_back(rate(output[0],output[2]));
    return output;
}

Statistics statistics(const Period& period) {
    using namespace std::chrono;
    const auto start=parseDay(period[0]),end=parseDay(period[1]);
    if(start>end) throw std::invalid_argument("开始日期须在结束日期之前。");
    Statistics stats{{period,{dateText(start-(end-start)-days(1)),dateText(start-days(1))},
                      {dateText(priorYear(start)),dateText(priorYear(end))}}, {},setting(statisticsKey(period),Json::object())};
    std::set<Owner> keys;
    std::array<std::map<Owner,Records>,3> grouped;
    std::array<bool,3> covered{};
    Json total=Json::array({"全所",""});
    for(size_t i=0;i<stats.periods.size();++i) {
        const auto rows=query(stats.periods[i]);
        covered[i]=!rows.empty();
        total.push_back(covered[i]?categoryCounts(rows):Json{});
        for(const auto& row:rows) {
            Owner owner{value(row,"警区"),value(row,"社区民警")};
            if(owner.first.empty()) owner.first="未分派";
            if(owner.second.empty()) owner.second="未分派";
            keys.insert(owner);
            grouped[i][owner].push_back(row);
        }
    }
    stats.rows.push_back(std::move(total));
    for(const auto& key:keys) {
        Json officer=Json::array({key.first,key.second});
        for(size_t i=0;i<grouped.size();++i) officer.push_back(covered[i]?categoryCounts(grouped[i][key]):Json{});
        stats.rows.push_back(std::move(officer));
    }
    return stats;
}

}
