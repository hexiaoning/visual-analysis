#include "incident_workspace.h"
#include "workspace_theme.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace visual {
namespace {

constexpr wchar_t workspaceClass[]=L"VisualAnalysisIncidentWorkspace";
constexpr UINT startWorker=WM_APP+1;
constexpr UINT_PTR workerWatch=1;

struct Workspace {
    std::filesystem::path installation;
    HWND status{};
    HANDLE process{},job{};

    ~Workspace() {
        if(job) CloseHandle(job);
        if(process) CloseHandle(process);
    }
};

void launch(HWND handle,Workspace& state) {
    if(state.process) return;
    const auto app=state.installation/L"incident";
    const auto python=app/L"runtime"/L"pythonw.exe";
    const auto script=app/L"main.py";
    if(!std::filesystem::is_regular_file(python) || !std::filesystem::is_regular_file(script)) {
        SetWindowTextW(state.status,L"此构建未安装警情分析组件。");
        return;
    }
    SetWindowTextW(state.status,L"正在打开警情分析…");
    auto command=L"\""+python.wstring()+L"\" -E -s -B -X utf8 \""+script.wstring()+
        L"\" --host "+std::to_wstring(reinterpret_cast<UINT_PTR>(handle));
    STARTUPINFOW startup{sizeof(STARTUPINFOW)};
    PROCESS_INFORMATION process{};
    if(!CreateProcessW(python.c_str(),command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW|CREATE_SUSPENDED,
                       nullptr,app.c_str(),&startup,&process)) {
        SetWindowTextW(state.status,L"警情分析组件启动失败。");
        return;
    }
    state.process=process.hProcess;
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
    ResumeThread(process.hThread);
    CloseHandle(process.hThread);
    SetTimer(handle,workerWatch,350,nullptr);
}

LRESULT CALLBACK workspaceProc(HWND handle,UINT message,WPARAM wparam,LPARAM lparam) {
    auto* state=reinterpret_cast<Workspace*>(GetWindowLongPtrW(handle,GWLP_USERDATA));
    switch(message) {
    case WM_NCCREATE: {
        const auto* params=reinterpret_cast<const CREATESTRUCTW*>(lparam);
        const auto& installation=*static_cast<const std::filesystem::path*>(params->lpCreateParams);
        SetWindowLongPtrW(handle,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(new Workspace{installation}));
        return TRUE;
    }
    case WM_CREATE:
        state->status=CreateWindowExW(0,L"STATIC",L"正在打开警情分析…",WS_CHILD|WS_VISIBLE|SS_LEFT,
            12,10,440,32,handle,nullptr,nullptr,nullptr);
        theme::styleControl(state->status);
        return 0;
    case startWorker:
        if(IsWindowVisible(handle)) {
            try { launch(handle,*state); }
            catch(const std::filesystem::filesystem_error&) {
                SetWindowTextW(state->status,L"无法读取警情分析组件。");
            }
        }
        return 0;
    case WM_SIZE:
        MoveWindow(state->status,12,10,std::max(int(LOWORD(lparam))-24,1),32,TRUE);
        return 0;
    case WM_TIMER:
        if(wparam==workerWatch && state->process && WaitForSingleObject(state->process,0)==WAIT_OBJECT_0) {
            KillTimer(handle,workerWatch);
            CloseHandle(state->process);
            state->process=nullptr;
            SetWindowTextW(state->status,L"警情分析组件已退出。点击顶部「警情筛选」可重新打开。");
        }
        return 0;
    case WM_NCDESTROY:
        SetWindowLongPtrW(handle,GWLP_USERDATA,0);
        delete state;
        break;
    }
    return DefWindowProcW(handle,message,wparam,lparam);
}

}

HWND createIncidentWorkspace(HWND parent,const std::filesystem::path& installation) {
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
    auto path=installation;
    auto handle=CreateWindowExW(WS_EX_CONTROLPARENT,workspaceClass,L"",WS_CHILD|WS_CLIPCHILDREN,
        0,0,0,0,parent,nullptr,GetModuleHandleW(nullptr),&path);
    if(!handle) throw std::runtime_error("无法创建警情筛选窗口。");
    return handle;
}

void activateIncidentWorkspace(HWND workspace) {
    PostMessageW(workspace,startWorker,0,0);
}

}
