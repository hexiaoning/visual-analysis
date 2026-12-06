#include "incident_workspace.h"
#include "operations_window.h"
#include "workspace_theme.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace visual {
namespace {

constexpr wchar_t workspaceClass[]=L"VisualAnalysisIncidentWorkspace";
constexpr UINT analysisButton=1, originalButton=2;
constexpr UINT startWorker=WM_APP+1;
constexpr UINT_PTR workerWatch=1;
constexpr int toolbarHeight=39;

struct Workspace {
    std::filesystem::path models,worker;
    HWND analysis{},original{},host{},legacy{},status{};
    HANDLE process{},job{};
    bool originalMode{};

    ~Workspace() {
        if(job) CloseHandle(job);
        if(process) CloseHandle(process);
    }
};

std::wstring quoted(const std::filesystem::path& path) {
    return L"\""+path.wstring()+L"\"";
}

void launch(Workspace& state) {
    if(state.process) {
        if(WaitForSingleObject(state.process,0)==WAIT_TIMEOUT) return;
        CloseHandle(state.process);
        state.process=nullptr;
    }
    const auto directory=state.worker.parent_path();
    const auto app=directory/L"incident";
    const auto python=app/L"runtime"/L"pythonw.exe";
    const auto script=app/L"main.py";
    const auto exe=directory/L"VisualAnalysis.exe";
    if(!std::filesystem::is_regular_file(python) || !std::filesystem::is_regular_file(script)) {
        SetWindowTextW(state.status,L"此构建未安装警情分析组件。可切换到「按原表筛选」。");
        return;
    }
    SetWindowTextW(state.status,L"正在打开警情分析…");
    auto command=quoted(python)+L" -E -B -X utf8 "+quoted(script)+L" --native "+quoted(exe)+
        L" --host "+std::to_wstring(reinterpret_cast<UINT_PTR>(state.host));
    STARTUPINFOW startup{sizeof(STARTUPINFOW)};
    PROCESS_INFORMATION process{};
    if(!CreateProcessW(python.c_str(),command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,
                       nullptr,app.c_str(),&startup,&process)) {
        SetWindowTextW(state.status,L"警情分析组件启动失败。");
        return;
    }
    state.process=process.hProcess;
    CloseHandle(process.hThread);
    SetTimer(GetParent(state.host),workerWatch,350,nullptr);
    if(!state.job) {
        state.job=CreateJobObjectW(nullptr,nullptr);
        if(state.job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if(!SetInformationJobObject(state.job,JobObjectExtendedLimitInformation,&limits,sizeof(limits))) {
                CloseHandle(state.job);
                state.job=nullptr;
            }
        }
    }
    if(state.job) AssignProcessToJobObject(state.job,state.process);
}

void layout(HWND handle,const Workspace& state) {
    RECT area{};
    GetClientRect(handle,&area);
    const int height=std::max(int(area.bottom)-toolbarHeight,1);
    MoveWindow(state.analysis,0,0,110,30,TRUE);
    MoveWindow(state.original,118,0,122,30,TRUE);
    MoveWindow(state.host,0,toolbarHeight,area.right,height,TRUE);
    MoveWindow(state.status,12,11,std::max(int(area.right)-24,1),32,TRUE);
    if(state.legacy) MoveWindow(state.legacy,0,toolbarHeight,area.right,height,TRUE);
}

LRESULT CALLBACK workspaceProc(HWND handle,UINT message,WPARAM wparam,LPARAM lparam) {
    auto* state=reinterpret_cast<Workspace*>(GetWindowLongPtrW(handle,GWLP_USERDATA));
    switch(message) {
    case WM_NCCREATE:
        SetWindowLongPtrW(handle,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(
            reinterpret_cast<const CREATESTRUCTW*>(lparam)->lpCreateParams));
        return TRUE;
    case WM_CREATE:
        state->analysis=CreateWindowExW(0,L"BUTTON",L"警情分析",WS_CHILD|WS_VISIBLE|WS_TABSTOP|BS_OWNERDRAW,
            0,0,0,0,handle,reinterpret_cast<HMENU>(UINT_PTR(analysisButton)),nullptr,nullptr);
        state->original=CreateWindowExW(0,L"BUTTON",L"按原表筛选",WS_CHILD|WS_VISIBLE|WS_TABSTOP|BS_OWNERDRAW,
            0,0,0,0,handle,reinterpret_cast<HMENU>(UINT_PTR(originalButton)),nullptr,nullptr);
        state->host=CreateWindowExW(0,L"STATIC",L"",WS_CHILD|WS_VISIBLE|WS_CLIPCHILDREN|WS_CLIPSIBLINGS,
            0,0,0,0,handle,nullptr,nullptr,nullptr);
        state->status=CreateWindowExW(0,L"STATIC",L"正在打开警情分析…",WS_CHILD|WS_VISIBLE|SS_LEFT,
            0,0,0,0,state->host,nullptr,nullptr,nullptr);
        theme::styleControl(state->analysis);
        theme::styleControl(state->original);
        theme::styleControl(state->status);
        return 0;
    case WM_SHOWWINDOW:
        if(wparam && !state->originalMode) PostMessageW(handle,startWorker,0,0);
        break;
    case startWorker:
        if(IsWindowVisible(handle) && !state->originalMode) {
            try { launch(*state); }
            catch(const std::filesystem::filesystem_error&) {
                SetWindowTextW(state->status,L"无法读取警情分析组件。");
            }
        }
        return 0;
    case WM_SIZE:
        layout(handle,*state);
        return 0;
    case WM_TIMER:
        if(wparam==workerWatch && state->process && WaitForSingleObject(state->process,0)==WAIT_OBJECT_0) {
            KillTimer(handle,workerWatch);
            CloseHandle(state->process);
            state->process=nullptr;
            SetWindowTextW(state->status,L"警情分析组件已退出。可点击「警情分析」重新打开。");
        }
        return 0;
    case WM_COMMAND:
        if(LOWORD(wparam)==analysisButton || LOWORD(wparam)==originalButton) {
            const bool original=LOWORD(wparam)==originalButton;
            if(original && !state->legacy) {
                try { state->legacy=createWorkflowPage(handle,state->models,state->worker,incidentWorkflow); }
                catch(const std::exception&) {
                    MessageBoxW(handle,L"无法打开原表筛选。",L"警情筛选",MB_OK|MB_ICONERROR);
                    return 0;
                }
            }
            state->originalMode=original;
            ShowWindow(state->host,original?SW_HIDE:SW_SHOW);
            if(state->legacy) ShowWindow(state->legacy,original?SW_SHOW:SW_HIDE);
            layout(handle,*state);
            InvalidateRect(state->analysis,nullptr,TRUE);
            InvalidateRect(state->original,nullptr,TRUE);
            if(!original) PostMessageW(handle,startWorker,0,0);
            return 0;
        }
        break;
    case WM_DRAWITEM: {
        const auto& item=*reinterpret_cast<const DRAWITEMSTRUCT*>(lparam);
        const bool selected=item.CtlID==(state->originalMode?originalButton:analysisButton);
        theme::drawButton(item,selected?theme::Button::Primary:theme::Button::Quiet);
        return TRUE;
    }
    case WM_NCDESTROY:
        SetWindowLongPtrW(handle,GWLP_USERDATA,0);
        delete state;
        break;
    }
    return DefWindowProcW(handle,message,wparam,lparam);
}

}

HWND createIncidentWorkspace(HWND parent,const std::filesystem::path& models,const std::filesystem::path& worker) {
    static const bool registered=[] {
        WNDCLASSW window{};
        window.hInstance=GetModuleHandleW(nullptr);
        window.lpfnWndProc=workspaceProc;
        window.lpszClassName=workspaceClass;
        window.hCursor=LoadCursorW(nullptr,IDC_ARROW);
        window.hbrBackground=theme::background();
        return RegisterClassW(&window)!=0 || GetLastError()==ERROR_CLASS_ALREADY_EXISTS;
    }();
    if(!registered) throw std::runtime_error("无法注册警情筛选窗口。");
    auto* state=new Workspace;
    state->models=models;
    state->worker=worker;
    auto handle=CreateWindowExW(WS_EX_CONTROLPARENT,workspaceClass,L"",WS_CHILD|WS_CLIPCHILDREN,
        0,0,0,0,parent,nullptr,GetModuleHandleW(nullptr),state);
    if(!handle) throw std::runtime_error("无法创建警情筛选窗口。");
    return handle;
}

bool requestIncidentWorkspaceClose(HWND workspace) {
    auto* state=reinterpret_cast<Workspace*>(GetWindowLongPtrW(workspace,GWLP_USERDATA));
    return !state || !state->legacy || requestWorkflowClose(state->legacy);
}

}
