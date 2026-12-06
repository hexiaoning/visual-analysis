#include "incident_workspace.h"
#include "incident_reports.h"
#include "local_images.h"
#include "workspace_theme.h"

#include <Windows.h>
#include <CommCtrl.h>
#include <Shellapi.h>
#include <ShlObj.h>
#include <wrl/client.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <future>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <variant>

namespace visual {
namespace {

namespace fs=std::filesystem;
using Microsoft::WRL::ComPtr;
using incident::Analysis;
using incident::Dashboard;
using incident::Period;
using incident::Statistics;
using incident::Strings;
using incident::Territory;

constexpr wchar_t workspaceClass[]=L"VisualAnalysisIncidentWorkspace";
constexpr wchar_t previewClass[]=L"VisualAnalysisIncidentPreview";
constexpr UINT_PTR watchWorker=1;
enum Command : unsigned {
    pageFiles=100, pageResults, pageStatistics, pageDashboard,
    addFiles, removeFiles, loadTerritories, columnSettings, loadPreferences, analyzeFiles, cancelWork,
    filterResults, showDetails, confirmCases, excludeCases, rejudgeCases, assignCases, confirmAddresses, exportCases,
    statPreset, startDate, endDate, statCategory, runStatistics, manualCounts, saveStatistics,
    stationName, reportMonth, outputFolder, chooseOutput, serviceLedger, generateDashboard, choosePreview,
    openHtml, openDeck, openFolder, tableId
};
struct FileInfo {fs::path path; std::string status;};
struct ColumnInfo {std::wstring title; int width;};
using Table=std::vector<std::vector<std::wstring>>;
using JobResult=std::variant<Analysis,Statistics,Dashboard,Strings,std::vector<Territory>,std::wstring>;

struct Workspace {
    HWND window{}, table{}, preview{}, status{}, progress{};
    std::map<unsigned,HWND> controls;
    std::vector<HWND> labels;
    std::vector<FileInfo> files;
    std::vector<Territory> territories;
    fs::path territoryFile;
    Json mapping=Json::object();
    Analysis analysis{{},Json::object()};
    std::optional<Statistics> comparison;
    std::optional<Dashboard> dashboard;
    cv::Mat image;
    Table rows;
    std::vector<size_t> identities;
    Period period{incident::localDate().substr(0,7)+"-01",incident::localDate()};
    std::string category="总警情";
    std::wstring station=L"派出所";
    std::wstring month=wide(incident::localDate().substr(0,7));
    fs::path folder;
    std::wstring message=L"请选择本机警情工作簿。";
    unsigned page=pageFiles;
    unsigned scope=0,poster=0,preset=1;
    std::future<JobResult> work;
    std::atomic<bool> cancel=false;
    std::mutex progressLock;
    std::string progressText;
    int progressValue=0;

    ~Workspace() {
        cancel=true;
        if(work.valid()) work.wait();
    }
};

struct DialogField {
    std::wstring label,value;
    std::vector<std::wstring> values;
    bool fixed=false;
};
struct Dialog {
    const wchar_t* title;
    std::vector<DialogField> fields;
    std::vector<HWND> inputs;
    unsigned height;
};

std::wstring text(HWND item) {
    const auto length=GetWindowTextLengthW(item);
    std::wstring result(static_cast<size_t>(length)+1,L'\0');
    GetWindowTextW(item,result.data(),length+1);
    result.resize(static_cast<size_t>(length));
    return result;
}

HWND item(HWND parent,const wchar_t* klass,const wchar_t* title,DWORD style,unsigned id=0) {
    const auto control=CreateWindowExW(0,klass,title,WS_CHILD|WS_VISIBLE|style,
        0,0,1,1,parent,reinterpret_cast<HMENU>(static_cast<UINT_PTR>(id)),GetModuleHandleW(nullptr),nullptr);
    if(!control) throw std::runtime_error("无法创建警情筛选控件。");
    theme::styleControl(control);
    return control;
}
void position(HWND control,int x,int y,int width,int height) {
    MoveWindow(control,x,y,std::max(1,width),std::max(1,height),TRUE);
}
void setCombo(HWND control,const std::vector<std::wstring>& values,const std::wstring& selected) {
    SendMessageW(control,CB_RESETCONTENT,0,0);
    int index=0;
    for(size_t i=0;i<values.size();++i) {
        SendMessageW(control,CB_ADDSTRING,0,reinterpret_cast<LPARAM>(values[i].c_str()));
        if(values[i]==selected) index=int(i);
    }
    SendMessageW(control,CB_SETCURSEL,index,0);
}
std::vector<std::wstring> wideList(const Strings& values) {
    std::vector<std::wstring> result;
    result.reserve(values.size());
    for(const auto& value:values) result.push_back(wide(value));
    return result;
}

INT_PTR CALLBACK dialogProc(HWND window,UINT message,WPARAM wparam,LPARAM lparam) {
    auto* state=reinterpret_cast<Dialog*>(GetWindowLongPtrW(window,DWLP_USER));
    if(message==WM_INITDIALOG) {
        state=reinterpret_cast<Dialog*>(lparam);
        SetWindowLongPtrW(window,DWLP_USER,reinterpret_cast<LONG_PTR>(state));
        SetWindowTextW(window,state->title);
        try {
            RECT bounds{};
            GetWindowRect(window,&bounds);
            const auto monitor=MonitorFromWindow(window,MONITOR_DEFAULTTONEAREST);
            MONITORINFO info{sizeof(MONITORINFO)};
            GetMonitorInfoW(monitor,&info);
            const int width=572;
            const int height=static_cast<int>(state->height);
            MoveWindow(window,(info.rcWork.left+info.rcWork.right-width)/2,
                       std::max(info.rcWork.top,(info.rcWork.top+info.rcWork.bottom-height)/2),width,height,FALSE);
            for(size_t i=0;i<state->fields.size();++i) {
                const auto& field=state->fields[i];
                const auto y=14+static_cast<int>(i)*32;
                const auto label=item(window,L"STATIC",field.label.c_str(),SS_CENTERIMAGE);
                position(label,14,y,166,25);
                const auto input=field.values.empty()?item(window,L"EDIT",field.value.c_str(),WS_TABSTOP|WS_BORDER|ES_AUTOHSCROLL):
                    item(window,WC_COMBOBOXW,L"",WS_TABSTOP|WS_VSCROLL|(field.fixed?CBS_DROPDOWNLIST:CBS_DROPDOWN));
                position(input,182,y,355,field.values.empty()?25:170);
                if(!field.values.empty()) {
                    setCombo(input,field.values,field.value);
                    if(!field.fixed) SetWindowTextW(input,field.value.c_str());
                }
                state->inputs.push_back(input);
            }
            const auto confirm=item(window,L"BUTTON",L"确定",BS_DEFPUSHBUTTON|WS_TABSTOP,IDOK);
            const auto cancel=item(window,L"BUTTON",L"取消",BS_PUSHBUTTON|WS_TABSTOP,IDCANCEL);
            position(confirm,343,height-74,91,29);
            position(cancel,446,height-74,91,29);
            return TRUE;
        } catch(...) { EndDialog(window,IDCANCEL); return TRUE; }
    }
    if(message==WM_COMMAND && (LOWORD(wparam)==IDOK || LOWORD(wparam)==IDCANCEL)) {
        if(LOWORD(wparam)==IDOK && state) {
            for(size_t i=0;i<state->inputs.size();++i) state->fields[i].value=text(state->inputs[i]);
        }
        EndDialog(window,LOWORD(wparam));
        return TRUE;
    }
    if(message==WM_CLOSE) {
        EndDialog(window,IDCANCEL);
        return TRUE;
    }
    return FALSE;
}

bool prompt(HWND owner,const wchar_t* title,std::vector<DialogField>& values) {
    struct alignas(DWORD) Template {DLGTEMPLATE header; WORD menu,klass,title;};
    Template layout{{WS_POPUP|WS_CAPTION|WS_SYSMENU|DS_MODALFRAME,0,0,0,0,300,200},0,0,0};
    Dialog dialog{title,values,{},std::max(125u,static_cast<unsigned>(values.size())*32+86)};
    const auto result=DialogBoxIndirectParamW(GetModuleHandleW(nullptr),&layout.header,
        GetAncestor(owner,GA_ROOT),dialogProc,reinterpret_cast<LPARAM>(&dialog));
    if(result==IDOK) {
        values=std::move(dialog.fields);
        return true;
    }
    return false;
}

std::vector<fs::path> pick(HWND window,bool multiple,bool save=false,bool folder=false) {
    const auto initialized=CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
    struct Apartment { HRESULT result; ~Apartment(){if(SUCCEEDED(result)) CoUninitialize();} } apartment{initialized};
    if(FAILED(initialized) && initialized!=RPC_E_CHANGED_MODE) throw std::runtime_error("无法初始化文件对话框。");
    ComPtr<IFileDialog> dialog;
    if(FAILED(CoCreateInstance(save?CLSID_FileSaveDialog:CLSID_FileOpenDialog,nullptr,CLSCTX_INPROC_SERVER,
                               IID_PPV_ARGS(&dialog)))) throw std::runtime_error("无法打开文件对话框。");
    FILEOPENDIALOGOPTIONS flags{};
    dialog->GetOptions(&flags);
    dialog->SetOptions(flags|FOS_FORCEFILESYSTEM|(multiple?FOS_ALLOWMULTISELECT:0)|(folder?FOS_PICKFOLDERS:0));
    const COMDLG_FILTERSPEC filter={L"Excel 工作簿",save?L"*.xlsx":L"*.xlsx;*.xls"};
    if(!folder) dialog->SetFileTypes(1,&filter);
    if(save) dialog->SetDefaultExtension(L"xlsx");
    const auto result=dialog->Show(GetAncestor(window,GA_ROOT));
    if(result==HRESULT_FROM_WIN32(ERROR_CANCELLED)) return {};
    if(FAILED(result)) throw std::runtime_error("无法选择文件。");
    const auto path=[](IShellItem* selected) {
        PWSTR raw{};
        if(FAILED(selected->GetDisplayName(SIGDN_FILESYSPATH,&raw))) throw std::runtime_error("无法读取所选文件路径。");
        const fs::path result(raw);
        CoTaskMemFree(raw);
        return result;
    };
    if(multiple) {
        ComPtr<IFileOpenDialog> opener;
        ComPtr<IShellItemArray> selected;
        if(FAILED(dialog.As(&opener)) || FAILED(opener->GetResults(&selected))) throw std::runtime_error("无法读取所选文件。");
        DWORD count{};
        selected->GetCount(&count);
        std::vector<fs::path> resultPaths;
        for(DWORD i=0;i<count;++i) {
            ComPtr<IShellItem> item;
            if(SUCCEEDED(selected->GetItemAt(i,&item))) resultPaths.push_back(path(item.Get()));
        }
        return resultPaths;
    }
    ComPtr<IShellItem> selected;
    if(FAILED(dialog->GetResult(&selected))) throw std::runtime_error("无法读取所选路径。");
    return {path(selected.Get())};
}

void message(Workspace& state,std::wstring value) {
    state.message=std::move(value);
    SetWindowTextW(state.status,state.message.c_str());
}

void columns(Workspace& state,const std::vector<ColumnInfo>& definitions) {
    ListView_SetItemCount(state.table,0);
    while(ListView_DeleteColumn(state.table,0)) {}
    for(size_t i=0;i<definitions.size();++i) {
        LVCOLUMNW column{};
        column.mask=LVCF_TEXT|LVCF_WIDTH|LVCF_SUBITEM;
        column.pszText=const_cast<wchar_t*>(definitions[i].title.c_str());
        column.cx=definitions[i].width;
        column.iSubItem=int(i);
        ListView_InsertColumn(state.table,int(i),&column);
    }
}

void refresh(Workspace& state) {
    state.rows.clear();
    state.identities.clear();
    if(state.page==pageFiles) {
        columns(state,{{L"警情工作簿",285},{L"本机路径",470},{L"识别状态",290}});
        for(const auto& file:state.files) state.rows.push_back({file.path.filename().native(),file.path.native(),wide(file.status)});
    } else if(state.page==pageResults) {
        columns(state,{{L"接警单编号",112},{L"报警时间",144},{L"案类",110},{L"专项标签",116},{L"警区",105},
                       {L"民警",100},{L"地址状态",110},{L"人工处理",115},{L"警情地址",220},{L"警情详情",420}});
        for(size_t i=0;i<state.analysis.rows.size();++i) {
            const auto& row=state.analysis.rows[i];
            const auto status=incident::describe(row.value("地址状态",Json{}));
            if(state.scope==0 && !row.value("待复核",false)) continue;
            if(state.scope==1 && status!="建议确认") continue;
            if(state.scope==2 && status!="未识别") continue;
            state.identities.push_back(i);
            auto& line=state.rows.emplace_back();
            for(const auto name:{"接警单编号","报警时间","案类","专项标签","警区","社区民警","地址状态","人工处理","警情地址","事件详情"})
                line.push_back(wide(incident::describe(row.value(name,Json{}))));
        }
    } else if(state.page==pageStatistics) {
        columns(state,{{L"警区／单位",220},{L"社区民警",175},{L"本期",115},{L"上期",115},{L"去年同期",120},
                       {L"环比",120},{L"同比",120}});
        if(state.comparison) for(const auto& row:state.comparison->rows) {
            std::vector<std::wstring> line={wide(incident::describe(row[0])),wide(incident::describe(row[1]))};
            for(const auto& value:incident::statisticValues(row,state.category,state.comparison->manual))
                line.push_back(value.is_null()?L"待填报":wide(incident::describe(value)));
            state.rows.push_back(std::move(line));
        }
    }
    ListView_SetItemCountEx(state.table,static_cast<int>(state.rows.size()),LVSICF_NOINVALIDATEALL);
    InvalidateRect(state.table,nullptr,TRUE);
    InvalidateRect(state.preview,nullptr,TRUE);
}

std::vector<size_t> selection(const Workspace& state,bool results=false) {
    std::vector<size_t> output;
    for(int i=-1;(i=ListView_GetNextItem(state.table,i,LVNI_SELECTED))>=0;) {
        const auto index=static_cast<size_t>(i);
        if(results && index<state.identities.size()) output.push_back(state.identities[index]);
        else if(!results && index<state.rows.size()) output.push_back(index);
    }
    return output;
}

HWND button(Workspace& state,unsigned id,const wchar_t* label) {
    return state.controls[id]=item(state.window,L"BUTTON",label,BS_OWNERDRAW|WS_TABSTOP,id);
}
HWND edit(Workspace& state,unsigned id,const std::wstring& value) {
    return state.controls[id]=item(state.window,L"EDIT",value.c_str(),WS_TABSTOP|WS_BORDER|ES_AUTOHSCROLL,id);
}
HWND combo(Workspace& state,unsigned id,const std::vector<std::wstring>& options,const std::wstring& selection) {
    const auto control=state.controls[id]=item(state.window,WC_COMBOBOXW,L"",CBS_DROPDOWNLIST|WS_VSCROLL|WS_TABSTOP,id);
    setCombo(control,options,selection);
    return control;
}
HWND caption(Workspace& state,const wchar_t* value) {
    const auto label=item(state.window,L"STATIC",value,SS_CENTERIMAGE);
    state.labels.push_back(label);
    return label;
}

void captureFields(Workspace& state) {
    if(state.page==pageStatistics && state.controls.contains(startDate)) {
        state.period={utf8(text(state.controls.at(startDate))),utf8(text(state.controls.at(endDate)))};
    } else if(state.page==pageDashboard && state.controls.contains(stationName)) {
        state.station=text(state.controls.at(stationName));
        state.month=text(state.controls.at(reportMonth));
        state.folder=fs::path(text(state.controls.at(outputFolder)));
    }
}

void arrange(Workspace& state) {
    RECT area{};
    GetClientRect(state.window,&area);
    const int width=area.right-24, height=area.bottom;
    for(unsigned i=0;i<4;++i) position(state.controls.at(pageFiles+i),12+int(i)*114,10,108,32);
    const auto place=[&](unsigned id,int x,int y,int sx,int sy=29) {
        if(const auto found=state.controls.find(id);found!=state.controls.end()) position(found->second,x,y,sx,sy);
    };
    const auto bar=[&](const std::vector<std::pair<unsigned,int>>& controls,int y) {
        int x=12;
        for(const auto& [id,buttonWidth]:controls) {
            place(id,x,y,buttonWidth,id==filterResults || id==statPreset || id==statCategory || id==choosePreview?190:29);
            x+=buttonWidth+6;
        }
    };
    int top=91;
    switch(state.page) {
    case pageFiles:
        bar({{addFiles,108},{removeFiles,94},{loadTerritories,106},{columnSettings,112},{loadPreferences,110},
             {analyzeFiles,94},{cancelWork,68}},52);
        break;
    case pageResults:
        bar({{filterResults,147},{showDetails,66},{confirmCases,72},{excludeCases,72},{rejudgeCases,72},
             {assignCases,72},{confirmAddresses,102},{exportCases,114}},52);
        break;
    case pageStatistics:
        bar({{statPreset,110},{startDate,106},{endDate,106},{statCategory,123},
             {runStatistics,72},{manualCounts,92},{saveStatistics,113}},52);
        break;
    case pageDashboard: {
        position(state.labels.at(0),12,52,36,29);
        place(stationName,52,52,144);
        position(state.labels.at(1),210,52,36,29);
        place(reportMonth,250,52,93);
        position(state.labels.at(2),357,52,64,29);
        place(outputFolder,426,52,std::max(130,width-600));
        place(chooseOutput,std::max(563,width-168),52,72);
        place(generateDashboard,std::max(638,width-89),52,100);
        bar({{serviceLedger,121},{choosePreview,121},{openHtml,112},{openDeck,118},{openFolder,105},{cancelWork,68}},88);
        top=126;
        break;
    }
    }
    position(state.table,12,top,width,height-top-40);
    position(state.preview,12,top,width,height-top-40);
    position(state.status,12,height-32,width-(state.work.valid()?163:0),26);
    position(state.progress,std::max(12,width-143),height-27,146,14);
}

void show(Workspace& state,unsigned page) {
    captureFields(state);
    state.page=page;
    for(auto it=state.controls.upper_bound(pageDashboard);it!=state.controls.end();) {
        DestroyWindow(it->second);
        it=state.controls.erase(it);
    }
    for(const auto label:state.labels) DestroyWindow(label);
    state.labels.clear();
    for(unsigned id=pageFiles;id<=pageDashboard;++id) InvalidateRect(state.controls.at(id),nullptr,TRUE);
    switch(page) {
    case pageFiles:
        button(state,addFiles,L"添加工作簿");
        button(state,removeFiles,L"移除所选");
        button(state,loadTerritories,L"导入辖区表");
        button(state,columnSettings,L"识别列设置");
        button(state,loadPreferences,L"警情前缀设置");
        button(state,analyzeFiles,L"开始分析");
        button(state,cancelWork,L"取消");
        break;
    case pageResults: {
        const std::vector<std::wstring> scopes={L"待复核",L"建议确认地址",L"未识别地址",L"全部明细"};
        combo(state,filterResults,scopes,scopes.at(state.scope));
        button(state,showDetails,L"查看");
        button(state,confirmCases,L"确认");
        button(state,excludeCases,L"排除");
        button(state,rejudgeCases,L"改判");
        button(state,assignCases,L"改派");
        button(state,confirmAddresses,L"批量确认地址");
        button(state,exportCases,L"导出分析 Excel");
        break;
    }
    case pageStatistics: {
        const std::vector<std::wstring> presets={L"本周",L"本月",L"上月",L"本年",L"近七天",L"近三十天",L"指定日期"};
        combo(state,statPreset,presets,presets.at(state.preset));
        edit(state,startDate,wide(state.period[0]));
        edit(state,endDate,wide(state.period[1]));
        combo(state,statCategory,wideList(incident::statisticsFields()),wide(state.category));
        button(state,runStatistics,L"查询");
        button(state,manualCounts,L"填报缺档");
        button(state,saveStatistics,L"导出统计 Excel");
        break;
    }
    case pageDashboard: {
        caption(state,L"单位");
        caption(state,L"月份");
        caption(state,L"输出目录");
        edit(state,stationName,state.station);
        edit(state,reportMonth,state.month);
        edit(state,outputFolder,state.folder.native());
        button(state,chooseOutput,L"浏览");
        button(state,generateDashboard,L"生成大屏");
        button(state,serviceLedger,L"填报服务台账");
        const auto options=wideList(incident::dashboardPages());
        combo(state,choosePreview,options,options.at(state.poster));
        button(state,openHtml,L"打开轮播 HTML");
        button(state,openDeck,L"打开 PowerPoint");
        button(state,openFolder,L"打开输出目录");
        button(state,cancelWork,L"取消");
        break;
    }
    }
    ShowWindow(state.table,page==pageDashboard?SW_HIDE:SW_SHOW);
    ShowWindow(state.preview,page==pageDashboard?SW_SHOW:SW_HIDE);
    if(state.work.valid()) {
        if(!state.controls.contains(cancelWork)) message(state,L"当前任务正在运行，可切回任务所在页面取消。");
    } else if(page==pageResults && state.analysis.rows.empty()) message(state,L"完成导入后会显示筛选结果。");
    else if(page==pageStatistics && !state.comparison) message(state,L"选择统计期间后点击查询。");
    else if(page==pageDashboard && !state.dashboard) message(state,L"填写月度信息后可生成三页大屏。");
    arrange(state);
    refresh(state);
}

void previewImage(Workspace& state) {
    state.image.release();
    if(state.dashboard) {
        const auto source=readImage(state.dashboard->images.at(state.poster));
        cv::cvtColor(source,state.image,cv::COLOR_BGR2BGRA);
    }
    InvalidateRect(state.preview,nullptr,TRUE);
}

template<class Task>
void launch(Workspace& state,Task task) {
    if(state.work.valid()) throw std::runtime_error("当前任务正在运行。");
    state.cancel=false;
    {
        std::scoped_lock lock(state.progressLock);
        state.progressText="正在处理…";
        state.progressValue=0;
    }
    state.work=std::async(std::launch::async,[&state,task=std::move(task)]() mutable -> JobResult {
        const auto update=[&state](const std::string& phase,int value) {
            std::scoped_lock lock(state.progressLock);
            state.progressText=phase;
            state.progressValue=value;
        };
        return task(state.cancel,incident::Progress(update));
    });
    ShowWindow(state.progress,SW_SHOW);
    SetTimer(state.window,watchWorker,90,nullptr);
    arrange(state);
}
void completed(Workspace& state) {
    using namespace std::chrono_literals;
    if(!state.work.valid()) return;
    if(state.work.wait_for(0ms)!=std::future_status::ready) {
        std::scoped_lock lock(state.progressLock);
        message(state,wide(state.progressText));
        SendMessageW(state.progress,PBM_SETPOS,state.progressValue,0);
        return;
    }
    KillTimer(state.window,watchWorker);
    ShowWindow(state.progress,SW_HIDE);
    try {
        auto result=state.work.get();
        if(auto* analysis=std::get_if<Analysis>(&result)) {
            state.analysis=std::move(*analysis);
            const auto reports=state.analysis.summary.value("reports",Strings{});
            for(size_t i=0;i<reports.size() && i<state.files.size();++i) state.files[i].status=reports[i];
            state.scope=0;
            show(state,pageResults);
            message(state,wide(std::format("分析完成，共 {} 条。合并重复 {} 条，累计库新增 {} 条。",
                state.analysis.rows.size(),state.analysis.summary.value("duplicate",size_t{}),
                state.analysis.summary.value("created",size_t{}))));
            const auto prefixes=state.analysis.summary.value("prefixes",Strings{});
            if(!prefixes.empty()) message(state,state.message+L" 发现常见前缀，可在导入页设置。");
        } else if(auto* stats=std::get_if<Statistics>(&result)) {
            state.comparison=std::move(*stats);
            refresh(state);
            const auto& dates=state.comparison->periods;
            message(state,wide("本期 "+dates[0][0]+" ~ "+dates[0][1]+"   上期 "+dates[1][0]+" ~ "+dates[1][1]+
                               "   去年同期 "+dates[2][0]+" ~ "+dates[2][1]));
        } else if(auto* dashboard=std::get_if<Dashboard>(&result)) {
            state.dashboard=std::move(*dashboard);
            state.poster=0;
            if(state.page==pageDashboard) setCombo(state.controls.at(choosePreview),wideList(incident::dashboardPages()),L"总览");
            previewImage(state);
            message(state,L"已生成三张 4K PNG、PowerPoint 和离线 HTML。");
        } else if(auto* territories=std::get_if<std::vector<Territory>>(&result)) {
            state.territories=std::move(*territories);
            incident::remember("jurisdiction",pathText(state.territoryFile));
            message(state,L"已导入辖区表，辖区条目 "+std::to_wstring(state.territories.size())+L" 条。");
        } else if(auto* names=std::get_if<Strings>(&result)) {
            auto choices=wideList(*names);
            choices.insert(choices.begin(),L"");
            std::vector<DialogField> fields;
            for(const auto& key:incident::caseFields())
                fields.push_back({wide(key),wide(state.mapping.value(key,std::string{})),choices,true});
            if(prompt(state.window,L"识别列设置",fields)) {
                state.mapping=Json::object();
                for(size_t i=0;i<fields.size();++i) if(!fields[i].value.empty())
                    state.mapping[incident::caseFields()[i]]=utf8(fields[i].value);
                incident::remember("columns",state.mapping);
                message(state,L"已保存列设置。");
            }
        } else message(state,std::get<std::wstring>(result));
    } catch(const std::exception& error) {
        message(state,wide(error.what()));
    }
    arrange(state);
}

Period range(unsigned preset) {
    using namespace std::chrono;
    const auto today=incident::parseDay(incident::localDate());
    const auto local=year_month_day(today);
    const auto month=local.year()/local.month();
    auto start=today,end=today;
    switch(preset) {
    case 0: start-=days((weekday(today).iso_encoding()+6)%7); break;
    case 1: start=sys_days(month/1); break;
    case 2: start=sys_days((month-months(1))/1); end=sys_days(month/1)-days(1); break;
    case 3: start=sys_days(local.year()/January/1); break;
    case 4: start-=days(6); break;
    case 5: start-=days(29); break;
    }
    return {incident::dateText(start),incident::dateText(end)};
}

void detail(Workspace& state,const std::vector<size_t>& chosen) {
    if(chosen.empty()) throw std::invalid_argument("请选择一条警情。");
    const auto& row=state.analysis.rows.at(chosen.front());
    std::wstring content;
    for(const auto label:{"接警单编号","报警时间","警情地址","事件详情","反馈内容","处理结果","案类","专项标签","命中依据","冲突证据"}) {
        const auto value=incident::describe(row.value(label,Json{}));
        if(!value.empty()) content+=wide(std::string(label)+"  "+value)+L"\n\n";
    }
    MessageBoxW(GetAncestor(state.window,GA_ROOT),content.c_str(),L"警情详情",MB_OK|MB_ICONINFORMATION);
}

void openPath(HWND window,const fs::path& target) {
    const auto code=ShellExecuteW(GetAncestor(window,GA_ROOT),L"open",target.c_str(),nullptr,nullptr,SW_SHOWNORMAL);
    if(reinterpret_cast<INT_PTR>(code)<=32) throw std::runtime_error("无法打开导出文件。");
}

void command(Workspace& state,unsigned id,unsigned notice) {
    if(id>=pageFiles && id<=pageDashboard) {
        if(id!=state.page) show(state,id);
        return;
    }
    if(id==cancelWork) {
        if(state.work.valid()) {state.cancel=true;message(state,L"正在取消…");}
        return;
    }
    if(id==filterResults && notice==CBN_SELCHANGE) {
        state.scope=static_cast<unsigned>(SendMessageW(state.controls.at(id),CB_GETCURSEL,0,0));
        refresh(state);
        return;
    }
    if(id==choosePreview && notice==CBN_SELCHANGE) {
        state.poster=static_cast<unsigned>(SendMessageW(state.controls.at(id),CB_GETCURSEL,0,0));
        previewImage(state);
        return;
    }
    if(id==statCategory && notice==CBN_SELCHANGE) {
        state.category=utf8(text(state.controls.at(id)));
        refresh(state);
        return;
    }
    if(id==statPreset && notice==CBN_SELCHANGE) {
        state.preset=static_cast<unsigned>(SendMessageW(state.controls.at(id),CB_GETCURSEL,0,0));
        if(state.preset<6) {
            state.period=range(state.preset);
            SetWindowTextW(state.controls.at(startDate),wide(state.period[0]).c_str());
            SetWindowTextW(state.controls.at(endDate),wide(state.period[1]).c_str());
        }
        return;
    }
    if(notice!=BN_CLICKED || !state.controls.contains(id)) return;
    if(state.work.valid()) throw std::runtime_error("当前任务正在运行。");
    captureFields(state);
    switch(id) {
    case addFiles:
        for(const auto& path:pick(state.window,true)) {
            const auto source=localPath(path);
            if(std::ranges::none_of(state.files,[&](const auto& entry){return _wcsicmp(entry.path.c_str(),source.c_str())==0;}))
                state.files.push_back({source,"待分析"});
        }
        refresh(state);
        break;
    case removeFiles: {
        auto choices=selection(state);
        for(auto i=choices.rbegin();i!=choices.rend();++i) state.files.erase(state.files.begin()+static_cast<ptrdiff_t>(*i));
        refresh(state);
        break;
    }
    case loadTerritories: {
        const auto selected=pick(state.window,false);
        if(selected.empty()) break;
        state.territoryFile=selected.front();
        launch(state,[path=state.territoryFile](const auto& stop,const auto& update) {
            update("读取辖区工作簿",20);
            return incident::readTerritories(path,stop);
        });
        break;
    }
    case columnSettings:
        if(state.files.empty()) throw std::invalid_argument("请先添加警情工作簿。");
        else launch(state,[file=state.files.front().path](const auto& stop,const auto& update) {
            update("读取可选表头",20);
            return incident::workbookColumns(file,stop);
        });
        break;
    case loadPreferences: {
        auto prefixes=incident::setting("prefixes",Strings{}).get<Strings>();
        std::wstring initial;
        for(const auto& entry:prefixes) initial+=(initial.empty()?L"":L"；")+wide(entry);
        if(state.analysis.summary.contains("prefixes")) for(const auto& hint:state.analysis.summary["prefixes"]) {
            const auto suggestion=hint.get<std::string>()+"：";
            if(std::ranges::find(prefixes,suggestion)==prefixes.end()) initial+=(initial.empty()?L"":L"；")+wide(suggestion);
        }
        std::vector<DialogField> fields={{L"前缀，用分号分隔",initial,{}}};
        if(prompt(state.window,L"警情前缀设置",fields)) {
            auto input=fields[0].value;
            Strings output;
            for(size_t from=0;;) {
                const auto end=input.find_first_of(L"；;",from);
                const auto label=incident::trim(utf8(input.substr(from,end==input.npos?end:end-from)));
                if(!label.empty()) output.push_back(label);
                if(end==input.npos) break;
                from=end+1;
            }
            incident::remember("prefixes",output);
            message(state,L"已保存前缀设置，重新分析时生效。");
        }
        break;
    }
    case analyzeFiles: {
        if(state.files.empty()) throw std::invalid_argument("请先添加警情工作簿。");
        std::vector<fs::path> paths;
        for(const auto& file:state.files) paths.push_back(file.path);
        if(state.territoryFile.empty()) {
            const auto existing=incident::setting("jurisdiction","");
            if(existing.is_string() && !existing.get_ref<const std::string&>().empty())
                state.territoryFile=textPath(existing.get_ref<const std::string&>());
        }
        launch(state,[files=std::move(paths),territories=state.territories,territoryFile=state.territoryFile,
                      mapping=state.mapping](const auto& stop,const auto& update) mutable {
            if(territories.empty() && !territoryFile.empty() && fs::is_regular_file(territoryFile))
                territories=incident::readTerritories(territoryFile,stop);
            return incident::analyze(files,territories,mapping,stop,update);
        });
        break;
    }
    case showDetails: detail(state,selection(state,true)); break;
    case confirmCases:
    case excludeCases:
    case rejudgeCases: {
        const auto choices=selection(state,true);
        if(choices.empty()) throw std::invalid_argument("请选择待处理的警情。");
        std::string category;
        if(id==rejudgeCases) {
            auto types=wideList(incident::caseCategories());
            types.emplace_back(L"其他");
            std::vector<DialogField> fields={{L"改判案类",types.front(),types,true}};
            if(!prompt(state.window,L"警情改判",fields)) break;
            category=utf8(fields.front().value);
        }
        incident::review(state.analysis.rows,choices,id==confirmCases?"confirm":id==excludeCases?"exclude":"rejudge",category);
        refresh(state);
        message(state,L"人工复核已写入累计库。");
        break;
    }
    case assignCases:
    case confirmAddresses: {
        const auto choices=selection(state,true);
        if(choices.empty()) throw std::invalid_argument("请选择待分派的警情。");
        if(id==confirmAddresses) {
            if(state.scope!=1) throw std::invalid_argument("请在「建议确认地址」选择待确认警情。");
            incident::assign(state.analysis.rows,choices);
        } else {
            const auto& row=state.analysis.rows.at(choices.front());
            const auto officers=state.analysis.summary.value("officers",Json::object());
            std::vector<std::wstring> zones,names;
            for(const auto& [zone,people]:officers.items()) {
                zones.push_back(wide(zone));
                for(const auto& person:people) {
                    auto name=wide(incident::describe(person));
                    if(std::ranges::find(names,name)==names.end()) names.push_back(std::move(name));
                }
            }
            std::vector<DialogField> fields={{L"警区",wide(incident::describe(row.value("警区",""))),zones},
                                              {L"民警",wide(incident::describe(row.value("社区民警",""))),names}};
            if(!prompt(state.window,L"指定警区和民警",fields)) break;
            const auto zone=incident::trim(utf8(fields[0].value)),name=incident::trim(utf8(fields[1].value));
            if(zone.empty() || name.empty()) throw std::invalid_argument("请填写警区和民警姓名。");
            incident::assign(state.analysis.rows,choices,zone,name);
        }
        refresh(state);
        message(state,L"已保存分派与地址别名。");
        break;
    }
    case exportCases:
    case saveStatistics: {
        if(id==exportCases && state.analysis.rows.empty()) throw std::invalid_argument("请先分析警情。");
        if(id==saveStatistics && !state.comparison) throw std::invalid_argument("请先查询统计数据。");
        const auto targets=pick(state.window,false,true);
        if(targets.empty()) break;
        if(id==exportCases) launch(state,[target=targets.front(),analysis=state.analysis](const auto&,const auto& update) {
            update("写入分析 Excel",30);
            incident::exportAnalysis(target,analysis);
            return L"已导出分析 Excel。"+target.native();
        });
        else launch(state,[target=targets.front(),stats=*state.comparison,
                           sources=state.analysis.summary.value("sources",Strings{})](const auto&,const auto& update) {
            update("写入统计 Excel",30);
            incident::exportStatistics(target,stats,sources);
            return L"已导出统计 Excel。"+target.native();
        });
        break;
    }
    case runStatistics:
        launch(state,[period=state.period](const auto&,const auto& update) {
            update("汇总警情累计库",35);
            return incident::statistics(period);
        });
        break;
    case manualCounts: {
        if(!state.comparison) throw std::invalid_argument("请先查询统计数据。");
        const auto selected=selection(state);
        const auto index=selected.empty()?0:selected.front();
        const auto& row=state.comparison->rows.at(index);
        const auto values=incident::statisticValues(row,state.category,state.comparison->manual);
        constexpr std::array names={L"本期",L"上期",L"去年同期"};
        std::vector<size_t> periods;
        std::vector<DialogField> fields;
        for(size_t period=0;period<3;++period) {
            if(!row[2+period].is_null()) continue;
            periods.push_back(period);
            fields.push_back({names[period],wide(incident::describe(values[period])),{}});
        }
        if(fields.empty()) throw std::invalid_argument("所选范围有库内实际数据，无需填报。");
        if(!prompt(state.window,L"人工填报缺档数据",fields)) break;
        auto manual=state.comparison->manual;
        for(size_t i=0;i<fields.size();++i) {
            const auto key=incident::statisticKey(row,state.category,periods[i]);
            const auto value=incident::trim(utf8(fields[i].value));
            if(value.empty()) manual.erase(key);
            else {
                long long number{};
                const auto parsed=std::from_chars(value.data(),value.data()+value.size(),number);
                if(parsed.ec!=std::errc{} || parsed.ptr!=value.data()+value.size() || number<0)
                    throw std::invalid_argument("数量须为非负整数。");
                manual[key]=number;
            }
        }
        incident::remember(incident::statisticsKey(state.comparison->periods[0]),manual);
        state.comparison->manual=std::move(manual);
        refresh(state);
        message(state,L"缺档期间的人工填报已保存。");
        break;
    }
    case chooseOutput: {
        const auto paths=pick(state.window,false,false,true);
        if(!paths.empty()) SetWindowTextW(state.controls.at(outputFolder),paths.front().c_str());
        break;
    }
    case serviceLedger: {
        const auto month=incident::trim(utf8(state.month));
        if(month.size()!=7) throw std::invalid_argument("月份格式为 YYYY-MM。");
        incident::parseDay(month+"-01");
        const auto key="service:"+month;
        const auto current=incident::setting(key,Json::object());
        std::vector<DialogField> fields;
        for(const auto& field:incident::serviceFields()) fields.push_back({wide(field),wide(incident::describe(current.value(field,Json{}))),{}});
        if(!prompt(state.window,L"为民服务台账",fields)) break;
        Json values=Json::object();
        for(size_t i=0;i<fields.size();++i) {
            const auto value=incident::trim(utf8(fields[i].value));
            if(value.empty()) continue;
            double amount{};
            const auto parsed=std::from_chars(value.data(),value.data()+value.size(),amount);
            if(parsed.ec!=std::errc{} || parsed.ptr!=value.data()+value.size() || !std::isfinite(amount) || amount<0. || amount>=1e12)
                throw std::invalid_argument("请输入有效的非负数。");
            values[incident::serviceFields()[i]]=amount;
        }
        incident::remember(key,values);
        message(state,L"月度服务台账已保存。");
        break;
    }
    case generateDashboard:
        if(state.folder.empty()) throw std::invalid_argument("请选择大屏输出目录。");
        else launch(state,[folder=state.folder,station=utf8(state.station),month=utf8(state.month)](const auto& stop,const auto& update) {
            return incident::exportDashboard(folder,station,month,stop,update);
        });
        break;
    case openHtml:
    case openDeck:
    case openFolder:
        if(!state.dashboard) throw std::invalid_argument("请先生成大屏。");
        openPath(state.window,id==openHtml?state.dashboard->html:id==openDeck?state.dashboard->deck:state.dashboard->deck.parent_path());
        break;
    default: break;
    }
}

LRESULT CALLBACK previewProc(HWND handle,UINT event,WPARAM wparam,LPARAM lparam) {
    if(event==WM_NCCREATE) {
        const auto* create=reinterpret_cast<const CREATESTRUCTW*>(lparam);
        SetWindowLongPtrW(handle,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(create->lpCreateParams));
    }
    if(event==WM_PAINT) {
        const auto* state=reinterpret_cast<const Workspace*>(GetWindowLongPtrW(handle,GWLP_USERDATA));
        PAINTSTRUCT paint{};
        const auto dc=BeginPaint(handle,&paint);
        RECT area{};
        GetClientRect(handle,&area);
        theme::fill(dc,area,theme::white);
        if(state && !state->image.empty()) {
            const auto& image=state->image;
            const double scale=std::min(double(area.right)/image.cols,double(area.bottom)/image.rows);
            const int width=int(image.cols*scale),height=int(image.rows*scale);
            BITMAPINFO info{};
            info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
            info.bmiHeader.biWidth=image.cols;
            info.bmiHeader.biHeight=-image.rows;
            info.bmiHeader.biPlanes=1;
            info.bmiHeader.biBitCount=32;
            info.bmiHeader.biCompression=BI_RGB;
            SetStretchBltMode(dc,HALFTONE);
            StretchDIBits(dc,(area.right-width)/2,(area.bottom-height)/2,width,height,0,0,image.cols,image.rows,
                          image.data,&info,DIB_RGB_COLORS,SRCCOPY);
        } else theme::text(dc,L"生成后可在这里预览。",area,theme::Font::Body,theme::muted,DT_CENTER|DT_VCENTER|DT_SINGLELINE);
        EndPaint(handle,&paint);
        return 0;
    }
    return DefWindowProcW(handle,event,wparam,lparam);
}

LRESULT CALLBACK procedure(HWND handle,UINT event,WPARAM wparam,LPARAM lparam) {
    auto* state=reinterpret_cast<Workspace*>(GetWindowLongPtrW(handle,GWLP_USERDATA));
    try {
        switch(event) {
        case WM_NCCREATE: {
            auto created=std::make_unique<Workspace>();
            created->window=handle;
            SetWindowLongPtrW(handle,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(created.release()));
            return TRUE;
        }
        case WM_CREATE:
            state->folder=incident::home()/L"输出"/L"平安大屏";
            state->station=wide(incident::describe(incident::setting("station","派出所")));
            state->mapping=incident::setting("columns",Json::object());
            state->table=item(handle,WC_LISTVIEWW,L"",WS_BORDER|WS_TABSTOP|LVS_REPORT|LVS_OWNERDATA,tableId);
            ListView_SetExtendedListViewStyle(state->table,LVS_EX_FULLROWSELECT|LVS_EX_GRIDLINES|LVS_EX_DOUBLEBUFFER);
            state->preview=CreateWindowExW(0,previewClass,L"",WS_CHILD|WS_BORDER,0,0,1,1,handle,nullptr,
                                           GetModuleHandleW(nullptr),state);
            state->status=item(handle,L"STATIC",state->message.c_str(),SS_CENTERIMAGE|SS_ENDELLIPSIS);
            state->progress=item(handle,PROGRESS_CLASSW,L"",PBS_SMOOTH);
            ShowWindow(state->progress,SW_HIDE);
            button(*state,pageFiles,L"导入分析");
            button(*state,pageResults,L"筛选结果");
            button(*state,pageStatistics,L"统计分析");
            button(*state,pageDashboard,L"平安大屏");
            show(*state,pageFiles);
            return 0;
        case WM_SIZE:
            if(state && state->controls.size()>=4) arrange(*state);
            return 0;
        case WM_TIMER:
            if(wparam==watchWorker) completed(*state);
            return 0;
        case WM_COMMAND:
            command(*state,LOWORD(wparam),HIWORD(wparam));
            return 0;
        case WM_NOTIFY: {
            const auto* item=reinterpret_cast<const NMHDR*>(lparam);
            if(item->idFrom==tableId && item->code==LVN_GETDISPINFOW) {
                auto& info=*reinterpret_cast<NMLVDISPINFOW*>(lparam);
                const auto i=static_cast<size_t>(info.item.iItem),j=static_cast<size_t>(info.item.iSubItem);
                if((info.item.mask&LVIF_TEXT) && info.item.pszText && info.item.cchTextMax>0) {
                    const auto* value=i<state->rows.size() && j<state->rows[i].size()?state->rows[i][j].c_str():L"";
                    wcsncpy_s(info.item.pszText,static_cast<size_t>(info.item.cchTextMax),value,_TRUNCATE);
                }
                return 0;
            }
            if(item->idFrom==tableId && item->code==NM_DBLCLK && state->page==pageResults)
                detail(*state,selection(*state,true));
            break;
        }
        case WM_DRAWITEM: {
            const auto& paint=*reinterpret_cast<const DRAWITEMSTRUCT*>(lparam);
            auto style=theme::Button::Quiet;
            if(paint.CtlID>=pageFiles && paint.CtlID<=pageDashboard)
                style=paint.CtlID==state->page?theme::Button::SelectedNavigation:theme::Button::Navigation;
            else if(paint.CtlID==analyzeFiles || paint.CtlID==generateDashboard || paint.CtlID==runStatistics)
                style=theme::Button::Primary;
            theme::drawButton(paint,style);
            return TRUE;
        }
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLORBTN:
        case WM_CTLCOLOREDIT: {
            const auto dc=reinterpret_cast<HDC>(wparam);
            SetTextColor(dc,theme::textColor);
            SetBkColor(dc,theme::white);
            return reinterpret_cast<LRESULT>(theme::surface());
        }
        case WM_NCDESTROY:
            KillTimer(handle,watchWorker);
            SetWindowLongPtrW(handle,GWLP_USERDATA,0);
            delete state;
            break;
        }
    } catch(const std::exception& error) {
        if(event==WM_NCCREATE) return FALSE;
        if(event==WM_CREATE) return -1;
        if(state && state->status) message(*state,wide(error.what()));
        return 0;
    }
    return DefWindowProcW(handle,event,wparam,lparam);
}

}

HWND createIncidentWorkspace(HWND parent,const std::filesystem::path&) {
    static const bool initialized=[] {
        const INITCOMMONCONTROLSEX controls{sizeof(INITCOMMONCONTROLSEX),ICC_LISTVIEW_CLASSES|ICC_PROGRESS_CLASS};
        if(!InitCommonControlsEx(&controls)) return false;
        WNDCLASSW workspace{};
        workspace.hInstance=GetModuleHandleW(nullptr);
        workspace.hCursor=LoadCursorW(nullptr,IDC_ARROW);
        workspace.hbrBackground=theme::background();
        workspace.lpszClassName=workspaceClass;
        workspace.lpfnWndProc=procedure;
        if(!RegisterClassW(&workspace) && GetLastError()!=ERROR_CLASS_ALREADY_EXISTS) return false;
        workspace.hbrBackground=theme::surface();
        workspace.lpfnWndProc=previewProc;
        workspace.lpszClassName=previewClass;
        return RegisterClassW(&workspace)!=0 || GetLastError()==ERROR_CLASS_ALREADY_EXISTS;
    }();
    if(!initialized) throw std::runtime_error("无法注册原生警情筛选窗口。");
    const auto result=CreateWindowExW(WS_EX_CONTROLPARENT,workspaceClass,L"",WS_CHILD|WS_CLIPCHILDREN|WS_CLIPSIBLINGS,
                                      0,0,0,0,parent,nullptr,GetModuleHandleW(nullptr),nullptr);
    if(!result) throw std::runtime_error("无法创建原生警情筛选工作区。");
    return result;
}

void activateIncidentWorkspace(HWND workspace) {
    InvalidateRect(workspace,nullptr,TRUE);
}

}
