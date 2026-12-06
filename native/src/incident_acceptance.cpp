#include "incident_reports.h"
#include "local_images.h"

#include <Windows.h>
#include <fstream>

namespace visual::incident {
namespace {

void require(bool condition,const char* error) {
    if(!condition) throw std::runtime_error(error);
}

}

Json verify(const Json& request,const std::atomic<bool>& cancel) {
    const auto root=localPath(textPath(request.at("output").get<std::string>()));
    if(!std::filesystem::create_directory(root)) throw std::invalid_argument("验收输出目录已经存在。");
    const auto override=environment(L"VISUAL_ANALYSIS_INCIDENT_HOME");
    struct RestoreHome {
        std::wstring value;
        ~RestoreHome() {SetEnvironmentVariableW(L"VISUAL_ANALYSIS_INCIDENT_HOME",value.empty()?nullptr:value.c_str());}
    } restore{override};
    if(!SetEnvironmentVariableW(L"VISUAL_ANALYSIS_INCIDENT_HOME",(root/L"ledger").c_str()))
        throw std::runtime_error("无法隔离验收台账。");

    const auto active=root/L"记录.xlsx",later=root/L"反馈.xlsx",district=root/L"辖区.xlsx";
    writeWorkbook(active,{
        {"封面",{Json::array({"警情说明"}),Json::array({"模拟工作簿"})}},
        {"警情",{
            Json::array({"本次测试警情"}),
            Json::array({"接警单编号","报警时间","警情地址","警情内容","反馈","报警细类"}),
            Json::array({"00000001","2026-12-06 08:00:00","模拟一路","有人进屋偷东西。","",""}),
            Json::array({"00000002","2026-12-06T09:00:00.123","模拟二路","报警人手机被偷。","",""}),
            Json::array({"00000003","2026-12-06 10:00:00","未知测试地点","邻居深夜打麻将，疑似扰民。","",""}),
            Json::array({"00000004","2025-12-06 10:00:00","模拟一路","举报销售过期食品。","",""}),
            Json::array({"00000005","2026-11-30 20:00:00","模拟二路","报警称遭遇电信诈骗。","",""}),
            Json::array({"00000006","2026-12-06 11:00:00","模拟一路附近","报警称遭受持刀抢劫。","",""})
        }}
    });
    writeWorkbook(later,{{"接处警反馈",{
        Json::array({"事件单编号","反馈内容","报警细类"}),
        Json::array({"00000001","经核实确有入室盗窃。","入室盗窃"})
    }}});
    writeWorkbook(district,{{"辖区表",{
        Json::array({"警区","姓名","管辖区域"}),
        Json::array({"甲区","测试甲","模拟一路"}),
        Json::array({"乙区","测试乙","模拟二路"})
    }}});
    const auto territories=readTerritories(district,cancel);
    const auto update=[](const std::string&,int){};
    auto report=analyze({active,later},territories,Json::object(),cancel,update);
    require(report.rows.size()==6 && report.summary.at("duplicate")==1 && report.summary.at("created")==6,
            "合并同编号与累计台账验收失败。");
    const auto& rows=report.rows;
    require(rows[0].at("接警单编号")=="00000001" && rows[0].at("案类")=="入室盗窃",
            "前导零或反馈分类验收失败。");
    require(rows[1].at("专项标签")==Json::array({"涉手机"}) && rows[1].at("报警时间")=="2026-12-06 09:00:00",
            "涉手机专项或日期归一验收失败。");
    require(rows[2].at("待复核")==true && rows[3].at("案类")=="食药环" && rows[4].at("案类")=="电信诈骗",
            "分类或待复核验收失败。");
    require(rows[5].at("案类")=="双抢" && rows[5].at("地址状态")=="建议确认","地址建议或双抢验收失败。");
    assign(report.rows,{2},"甲区","测试甲");
    review(report.rows,{2},"exclude");
    auto rerun=analyze({active,later},territories,Json::object(),cancel,update);
    require(rerun.summary.at("created")==0 && rerun.rows[2].at("人工处理")=="人工排除" &&
            rerun.rows[2].at("社区民警")=="测试甲","人工复核和地址别名重导入验收失败。");
    review(rerun.rows,{2},"rejudge","涉赌");
    review(rerun.rows,{1},"rejudge","扒窃");
    const auto stats=statistics({"2026-12-01","2026-12-06"});
    require(stats.rows.at(0).at(2).at("总警情")==4 && stats.rows.at(0).at(2).at("涉赌")==1 &&
            stats.rows.at(0).at(3).at("总警情")==1 && stats.rows.at(0).at(4).at("总警情")==1,
            "同比、环比或人工改判验收失败。");
    const auto missing=statistics({"2026-12-06","2026-12-06"});
    require(statisticValues(missing.rows.at(0),"总警情",missing.manual).at(1).is_null(),"缺档期间须保持缺失。");
    const auto analysis=root/L"分类.xlsx",comparison=root/L"统计.xlsx";
    exportAnalysis(analysis,rerun);
    exportStatistics(comparison,stats);
    const auto exported=readWorkbook(analysis,cancel);
    require(exported.size()==6 && exported[1].name=="分类明细" && exported[1].rows.size()==7 &&
            cellAt(exported[1].rows[1],0).value=="00000001","六个工作表或文本编号验收失败。");
    try {
        exportAnalysis(active,rerun);
        throw std::logic_error("导出覆盖了原始警情工作簿。");
    } catch(const std::invalid_argument&) {}
    remember("service:2026-12",{{"破案数",3},{"调解数",1}});
    const auto dashboard=exportDashboard(root/L"大屏","模拟单位","2026-12",cancel,update);
    for(const auto& image:dashboard.images) {
        const auto pixels=readImage(image);
        require(pixels.cols==3840 && pixels.rows==2160,"大屏 4K 预览验收失败。");
    }
    std::ifstream input(dashboard.html,std::ios::binary);
    const std::string html(std::istreambuf_iterator<char>(input),{});
    require(html.find("近30天走势")!=html.npos && html.find("各警区环比")!=html.npos &&
            html.find("纠纷处结率")!=html.npos && html.find("00000001")==html.npos && html.find("未知测试地点")==html.npos,
            "大屏报表结构或隐私验收失败。");
    return {{"passed",true},{"detail",pathText(analysis)},{"statistics",pathText(comparison)},
            {"powerpoint",pathText(dashboard.deck)},{"html",pathText(dashboard.html)},{"rows",rerun.rows.size()}};
}

}
