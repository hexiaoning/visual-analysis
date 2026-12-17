@echo off
setlocal
if "%~2"=="" (
  echo Usage: build.cmd opencv-build-root scratch-output-directory
  exit /b 2
)
set "OCV=%~f1"
set "OUT=%~f2"
set "SRC=%~dp0"
if not exist "%OCV%\x64\vc16\lib\opencv_world4130.lib" exit /b 2
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%\" exit /b 2
if not defined VSCMD_VER (
  call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul
  if errorlevel 1 exit /b 1
)
pushd "%OUT%" || exit /b 1
set "PATH=%OCV%\x64\vc16\bin;%PATH%"
cl.exe /nologo /EHsc /std:c++20 /O2 /MD /utf-8 /I"%OCV%\include" /c "%SRC%line_inverse.cpp" "%SRC%main.cpp" "%SRC%tests.cpp" || goto failed
link.exe /nologo /OUT:portrait_shutter.exe main.obj line_inverse.obj /LIBPATH:"%OCV%\x64\vc16\lib" opencv_world4130.lib || goto failed
link.exe /nologo /OUT:test_shutter.exe tests.obj line_inverse.obj /LIBPATH:"%OCV%\x64\vc16\lib" opencv_world4130.lib || goto failed
.\test_shutter.exe || goto failed
popd
exit /b 0
:failed
popd
exit /b 1
