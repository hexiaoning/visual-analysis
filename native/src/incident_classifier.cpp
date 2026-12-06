#include "incident_classifier.h"
#include "incident_rules_data.h"

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <regex>
#include <set>
#include <string_view>
#include <utility>

namespace visual::incident {
namespace {

const Json& rules() {
    static const auto data=Json::parse(ruleData);
    return data;
}

std::wstring wide(std::string_view text) { return textPath(text).native(); }
bool includes(std::string_view text,std::string_view word) {
    return !word.empty() && text.find(word)!=text.npos;
}
bool in(const Strings& items,std::string_view value) {
    return std::ranges::find(items,value)!=items.end();
}
void add(Strings& items,const std::string& value) {
    if(!in(items,value)) items.push_back(value);
}
bool any(std::string_view text,const Json& words) {
    return std::ranges::any_of(words,[&](const Json& term){return includes(text,term.get_ref<const std::string&>());});
}
std::string field(const Json& row,const std::string& key) {
    const auto found=row.find(key);
    if(found==row.end() || found->is_null()) return {};
    return found->is_string()?found->get<std::string>():found->dump();
}
std::string join(const Strings& words,std::string_view separator) {
    std::string joined;
    for(const auto& word:words) {
        if(!joined.empty()) joined+=separator;
        joined+=word;
    }
    return joined;
}
std::string longest(std::string_view text,const Json& choices) {
    if(choices.is_string()) {
        const auto& word=choices.get_ref<const std::string&>();
        return includes(text,word)?word:std::string{};
    }
    std::string result;
    for(const auto& term:choices) {
        const auto& word=term.get_ref<const std::string&>();
        if(word.size()>result.size() && includes(text,word)) result=word;
    }
    return result;
}
std::string combination(std::string_view text,const Json& groups) {
    for(const auto& group:groups) {
        Strings matches;
        for(const auto& choices:group) {
            auto term=longest(text,choices);
            if(term.empty()) break;
            matches.push_back(std::move(term));
        }
        if(!matches.empty() && matches.size()==group.size()) return join(matches,"＋");
    }
    return {};
}

const std::wregex& pattern(const std::string& expression) {
    // Per-thread caches keep classification workers independent.
    thread_local std::map<std::string,std::wregex> cache;
    auto found=cache.find(expression);
    if(found==cache.end()) {
        found=cache.try_emplace(expression,wide(expression),
                                std::regex_constants::ECMAScript|std::regex_constants::icase).first;
    }
    return found->second;
}
const std::wregex& named(const std::string& key) {
    return pattern(rules()["patterns"][key].get_ref<const std::string&>());
}
Strings terms(const std::wstring& input,const std::string& expression) {
    Strings hits;
    for(std::wsregex_iterator i(input.begin(),input.end(),pattern(expression)),end;i!=end;++i) {
        add(hits,utf8(i->str()));
    }
    return hits;
}
bool matches(const std::wstring& input,const char* name) {
    return std::regex_search(input,named(name));
}
std::vector<std::wstring> clauses(const std::string& text) {
    const auto input=wide(text);
    std::vector<std::wstring> result;
    for(std::wsregex_token_iterator i(input.begin(),input.end(),named("CLAUSE"),-1),end;i!=end;++i) {
        if(i->length()) result.push_back(i->str());
    }
    return result;
}
std::string evidenceLine(const std::string& category,const std::string& source,std::string_view text) {
    auto excerpt=wide(text);
    if(excerpt.size()>160) {
        excerpt.resize(160);
        if(excerpt.back()>=0xd800 && excerpt.back()<=0xdbff) excerpt.pop_back();
    }
    return category+" · "+source+"「"+utf8(excerpt)+"」";
}

std::wstring nearby(std::wstring_view text,size_t start,bool spanCommas=false) {
    const auto slice=text.substr(start,32);
    constexpr std::wstring_view sentence=L"。；！？;!?\r\n";
    constexpr std::wstring_view clause=L"，。；：！？,;!?\r\n";
    return std::wstring(slice.substr(0,slice.find_first_of(spanCommas?sentence:clause)));
}
bool confirmed(const std::wstring& text,size_t start,const Json& targets) {
    for(const auto& item:rules()["fieldConfirm"]) {
        const auto cue=wide(item.get_ref<const std::string&>());
        for(auto pos=text.find(cue,start);pos!=text.npos;pos=text.find(cue,pos+cue.size())) {
            const std::wstring_view prefix(text.data(),pos);
            if(prefix.ends_with(L"未") || prefix.ends_with(L"没有") || prefix.ends_with(L"无法") ||
               prefix.ends_with(L"不能") || prefix.ends_with(L"尚未")) continue;
            const auto context=utf8(nearby(text,pos+cue.size()));
            if(includes(context,"并无") || includes(context,"没有") || includes(context,"不存在") ||
               includes(context,"未发现") || includes(context,"是否")) continue;
            if(any(context,targets)) return true;
        }
    }
    return false;
}
std::string explicitReview(const std::string& text,const Json& words,const Json& targets,bool clarified) {
    const auto term=longest(text,words);
    if(term.empty() || targets.empty()) return term;
    const bool canClarify=term.starts_with("未见") || term.starts_with("没有") ||
        term.starts_with("并未") || term.starts_with("无") || includes(term,"未发现") ||
        includes(term,"不属实") || includes(term,"误会");
    if(canClarify && (clarified || confirmed(wide(text),wide(std::string_view(text).substr(0,text.rfind(term)+term.size())).size(),targets)))
        return {};
    return term;
}
std::string contextualReview(const std::string& text,const Json& targets,bool clarified) {
    if(text.empty() || targets.empty() || clarified) return {};
    const auto input=wide(text);
    for(const bool uncertain:{true,false}) {
        for(const auto& item:rules()[uncertain?"fieldUncertain":"fieldDenial"]) {
            const auto cue=wide(item.get_ref<const std::string&>());
            for(auto pos=input.find(cue);pos!=input.npos;pos=input.find(cue,pos+cue.size())) {
                const auto context=nearby(input,pos,uncertain);
                const auto term=utf8(context);
                if(uncertain && !includes(term,"是否") && !includes(term,"有无") && !includes(term,"有没有")) continue;
                if(any(term,targets) && !confirmed(input,pos+context.size(),targets)) return term;
            }
        }
    }
    return {};
}

Classification fieldEvidence(const Json& row) {
    static const Json empty=Json::array();
    static const Strings fields={"报警子类","报警细类","报警类型","报警类别"};
    static const Strings narrative={"事件详情","反馈内容","处理结果","报警子类","报警细类","报警类型"};
    static const Strings outcome={"反馈内容","处理结果"};
    const auto value=[&](const std::string& key) {
        auto result=field(row,key);
        if(result.empty() && key=="报警类别") result=field(row,"警情类别");
        return result;
    };
    struct Hit { size_t priority; std::string category; Strings positives,negatives; bool weak; };
    std::vector<Hit> hits;
    const auto& settings=rules()["field"];
    const auto details=value("事件详情");
    for(const auto& rule:settings["rules"]) {
        Hit hit{fields.size(),rule["category"].get<std::string>(),{},{},false};
        const auto& targets=rule.contains("context_targets")?rule["context_targets"]:empty;
        for(size_t i=0;i<fields.size();++i) {
            const auto term=longest(value(fields[i]),rule["structured"]);
            if(term.empty()) continue;
            hit.positives.push_back(evidenceLine(hit.category,fields[i],term));
            hit.priority=i;
            break;
        }
        if(const auto term=longest(details,rule["keywords"]); !term.empty()) {
            hit.positives.push_back(evidenceLine(hit.category,"事件详情",term));
        } else if(const auto combined=combination(details,rule.value("all_of",empty)); !combined.empty()) {
            hit.positives.push_back(evidenceLine(hit.category,"事件详情组合",combined));
        } else if(hit.positives.empty()) {
            const auto weak=combination(details,rule.value("review_all_of",empty));
            if(!weak.empty()) {
                hit.positives.push_back(evidenceLine(hit.category,"事件详情待核实组合",weak));
                hit.weak=true;
            }
        }
        if(hit.positives.empty()) continue;
        const bool outcomeConfirmed=!targets.empty() && std::ranges::any_of(outcome,[&](const auto& name) {
            return confirmed(wide(value(name)),0,targets);
        });
        for(const auto& name:narrative) {
            const auto text=value(name);
            const bool clarified=outcomeConfirmed && name=="事件详情";
            auto term=explicitReview(text,rule.value("exclude",empty),targets,clarified);
            if(term.empty()) term=explicitReview(text,settings["review_keywords"],targets,clarified);
            if(term.empty()) term=contextualReview(text,targets,clarified);
            if(!term.empty()) hit.negatives.push_back(evidenceLine(hit.category,name,term));
        }
        for(const auto& name:outcome) {
            const auto text=value(name);
            auto term=longest(text,rule.value("outcome_exclude",empty));
            if(term.empty()) term=longest(text,settings["outcome_review_keywords"]);
            if(!term.empty()) hit.negatives.push_back(evidenceLine(hit.category,name,term));
        }
        hits.push_back(std::move(hit));
    }
    std::ranges::stable_sort(hits,{},&Hit::priority);
    Classification result;
    result.review=hits.size()>1;
    for(auto& hit:hits) {
        result.categories.push_back(std::move(hit.category));
        result.evidence.insert(result.evidence.end(),hit.positives.begin(),hit.positives.end());
        result.conflicts.insert(result.conflicts.end(),hit.negatives.begin(),hit.negatives.end());
        result.review|=hit.weak || !hit.negatives.empty();
    }
    return result;
}

struct Narrative {
    std::map<std::string,Strings> hits;
    Strings categories;
    std::string primary;
    std::string review;
};
Narrative narrativeEvidence(const Json& row) {
    const auto& data=rules();
    const auto input=wide(field(row,"事件详情")+" "+field(row,"警情类别")+" "+field(row,"报警类型"));
    Narrative result;
    std::set<std::string> weak;
    for(const auto& name:caseCategories()) {
        if(!data["strong"].contains(name)) continue;
        auto words=terms(input,data["strong"][name].get<std::string>());
        if(words.empty() && (name=="涉手机" || name=="电动车电瓶")) {
            const auto anchor=std::string(name=="涉手机"?"手机":"电动车|电瓶车|电动自行车|电动三轮车|电驴");
            const auto action=std::string(name=="涉手机"?"偷|盗|窃|扒|抢走|顺走|拿走|摸走":"偷|盗|窃|拆走|骑走|推走");
            words=terms(input,"(?:"+anchor+")[^。！？；]{0,8}(?:"+action+")|(?:"+action+")[^。！？；]{0,8}(?:"+anchor+")");
            if(!words.empty() && !terms(input,data["excluded"][name].get<std::string>()).empty()) words.clear();
        }
        if(name=="电信诈骗" && words.empty()) {
            words=terms(input,"被骗|诈骗|冒充|骗取|上当");
            if(!words.empty()) {
                const auto channels=terms(input,"电话|网络|短信|微信|网购|转账|客服|app|验证码|远程|扫码");
                if(channels.empty()) weak.insert(name);
                else words.insert(words.end(),channels.begin(),channels.end());
            }
        }
        if(name=="盗窃车内财物" && !words.empty() &&
           std::ranges::all_of(words,[](const auto& hit){return includes(hit,"车窗");}) &&
           terms(input,"现金|财物|物品|钱包|手机|背包|首饰|电脑|香烟").empty()) weak.insert(name);
        if(words.empty() && data["weak"].contains(name) &&
           (!data["excluded"].contains(name) || terms(input,data["excluded"][name].get<std::string>()).empty())) {
            words=terms(input,data["weak"][name].get<std::string>());
            if(!words.empty()) weak.insert(name);
        }
        if(!words.empty()) result.hits.emplace(name,std::move(words));
    }
    for(const auto& name:caseCategories()) {
        if((name=="涉手机" || name=="电动车电瓶" || name=="盗窃车内财物") && result.hits.contains(name))
            result.categories.push_back(name);
    }
    if(!result.hits.contains("盗窃") && !result.categories.empty() &&
       terms(input,data["excluded"]["盗窃"].get<std::string>()).empty()) {
        result.hits["盗窃"]={};
        if(std::ranges::all_of(result.categories,[&](const auto& name){return weak.contains(name);})) weak.insert("盗窃");
    }
    Strings types;
    for(const auto& [name,w]:result.hits) types.push_back(name);
    result.primary=primaryCategory(types);
    Strings tentative;
    if(weak.contains(result.primary)) tentative.push_back(result.primary);
    for(const auto& name:result.categories) if(weak.contains(name)) tentative.push_back(name);
    if(!tentative.empty()) result.review="从宽或证据不足："+join(tentative,"、");
    return result;
}

bool resolve(const std::vector<std::pair<std::string,std::string>>& sources,const std::string& category,
             bool theft,Classification& result) {
    bool definitive=false;
    const auto& targets=rules()["targets"][category];
    const auto outcome=rules()["outcomeFields"].get<Strings>();
    for(const auto& [source,text]:sources) {
        for(const auto& clause:clauses(text)) {
            const auto description=utf8(clause);
            const bool official=in(outcome,source) || matches(clause,"CHECKED");
            const bool related=any(description,targets);
            std::wsmatch exclusion;
            bool excluded=std::regex_search(clause,exclusion,named("UNTRUE"));
            if(!excluded && theft && (category!="涉手机" || matches(clause,"PHONE")) &&
               (category!="电动车电瓶" || matches(clause,"BATTERY") || includes(description,"电瓶"))) {
                excluded=std::regex_search(clause,exclusion,named("LOSS_ONLY"));
            }
            const auto note=evidenceLine(category,source,description);
            if(excluded && official && !matches(exclusion.prefix().str(),"UNRESOLVED")) {
                definitive=true;
                add(result.conflicts,note);
            } else if(excluded || (related && matches(clause,"DENIAL")) || matches(clause,"LIMITED")) {
                add(result.conflicts,note);
            } else if(official && related && matches(clause,"RESTORED")) {
                definitive=false;
                add(result.evidence,note);
            }
        }
    }
    return definitive;
}

}

const Strings& caseCategories() {
    static const auto categories=rules()["categories"].get<Strings>();
    return categories;
}

std::string primaryCategory(const Strings& categories) {
    static const auto primary=rules()["primary"].get<Strings>();
    for(const auto& name:primary) if(in(categories,name)) return name;
    return "其他";
}

Classification classify(const Json& row) {
    auto result=fieldEvidence(row);
    const auto fieldCategories=std::exchange(result.categories,{});
    const auto narrative=narrativeEvidence(row);
    const auto& data=rules();
    const auto order=data["order"].get<Strings>();
    const auto theft=data["theft"].get<Strings>();
    const auto tags=data["special"].get<Strings>();
    std::map<std::string,int> grades;
    const auto offer=[&](const std::string& category,const std::string& source,const std::string& text,int grade) {
        if(!in(order,category)) return;
        grades[category]=std::max(grades[category],grade);
        if(!text.empty()) add(result.evidence,evidenceLine(category,source,text));
    };
    for(const auto& category:fieldCategories) {
        int grade=2;
        for(const auto& entry:result.evidence) if(entry.starts_with(category+" · 报警")) grade=3;
        for(const auto& entry:result.evidence) if(entry.starts_with(category+" · 事件详情待核实")) grade=1;
        offer(category,"","",grade);
    }

    auto candidates=narrative.categories;
    if(!in(candidates,narrative.primary)) candidates.insert(candidates.begin(),narrative.primary);
    else std::rotate(candidates.begin(),std::ranges::find(candidates,narrative.primary),
                     std::ranges::find(candidates,narrative.primary)+1);
    for(const auto& category:candidates) {
        const auto hits=narrative.hits.find(category);
        const Strings words=hits==narrative.hits.end()?Strings{}:hits->second;
        const std::string label=data["numbered"].value(category,category);
        const bool tentative=!narrative.review.empty() && (includes(narrative.review,category) ||
            includes(narrative.review,label) || (narrative.primary==category && narrative.categories.empty()) ||
            std::ranges::any_of(words,[&](const auto& term){return includes(narrative.review,term);}));
        offer(category,"小林命中词",join(words,"、"),tentative?1:2);
    }
    for(const auto& item:data["structuredFields"]) {
        const auto name=item.get<std::string>();
        const auto hint=field(row,name);
        for(const auto& [category,words]:data["explicit"].items()) {
            if(hint==category || std::ranges::any_of(words,[&](const auto& term){return term==hint;}))
                offer(category,name,hint,3);
        }
    }

    auto details=field(row,"事件详情");
    if(details.empty()) details=field(row,"警情内容");
    if(details.empty()) details=field(row,"报警内容");
    for(const auto& clause:clauses(details)) {
        if(matches(clause,"DENIAL") || matches(clause,"DIGITAL")) continue;
        std::wsmatch transfer;
        if(!std::regex_search(clause,transfer,named("TRANSFER"))) continue;
        const auto description=utf8(clause);
        if(matches(clause,"THEFT_ACTION") && matches(clause,"PROPERTY")) offer("盗窃","事件详情",description,2);
        for(const auto& [category,key]:std::array<std::pair<const char*,const char*>,2>{{
            {"涉手机","PHONE"},{"电动车电瓶","BATTERY"}}}) {
            std::wsmatch anchor;
            if(std::regex_search(clause,anchor,named(key)) && std::abs(anchor.position()-transfer.position())<=20)
                offer(category,"事件详情",description,2);
        }
    }
    for(const auto& [category,words]:narrative.hits) {
        if(grades.contains(category) || category=="盗窃" || !data["explicit"].contains(category)) continue;
        const auto accepted=data["explicit"][category].get<Strings>();
        if(std::ranges::any_of(words,[&](const auto& word){return in(accepted,word);}))
            offer(category,"小林补充线索",join(words,"、"),1);
    }
    if(grades.contains("双抢") && grades.contains("盗窃") &&
       std::ranges::none_of(theft,[&](const auto& category){return grades.contains(category);}) &&
       !matches(wide(details),"THEFT_ACTION") && !any(details,data["explicit"]["盗窃"])) grades.erase("盗窃");

    std::vector<std::pair<std::string,std::string>> sources={{"事件详情",details}};
    for(const auto& item:data["outcomeFields"]) {
        const auto name=item.get<std::string>();
        auto text=field(row,name);
        if(!text.empty()) sources.emplace_back(name,std::move(text));
    }
    for(const auto& category:order) {
        if(grades.contains(category) && resolve(sources,category,category=="盗窃" || in(theft,category) ||
                                               in(tags,category),result)) grades.erase(category);
    }
    for(const auto& category:theft) {
        if(grades.contains(category)) grades["盗窃"]=std::max(grades["盗窃"],grades.at(category));
    }
    const bool detailed=std::ranges::any_of(theft,[&](const auto& name){return grades.contains(name);});
    size_t mainCount=0;
    bool mainOutsideTheft=false;
    bool tentative=false;
    for(const auto& [category,grade]:grades) {
        tentative|=grade==1;
        if(in(tags,category) || (detailed && category=="盗窃")) continue;
        ++mainCount;
        mainOutsideTheft|=!in(theft,category);
    }
    if(mainCount>1 && mainOutsideTheft) add(result.conflicts,"存在多个主案类候选，需要结合案情确认");
    if(tentative && !narrative.review.empty()) add(result.conflicts,narrative.review);
    for(const auto& category:order) if(grades.contains(category)) result.categories.push_back(category);
    result.review|=tentative || !result.conflicts.empty();
    return result;
}

}
