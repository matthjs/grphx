@echo off
rem Runs clang-tidy over all sources. Usage: tools\tidy.bat [--fix] [extra clang-tidy args]
setlocal enabledelayedexpansion
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0.."
set "TIDY=%ProgramFiles%\LLVM\bin\clang-tidy.exe"
set "STATUS=0"
for /r src %%f in (*.cpp) do (
    "%TIDY%" -p build\windows-debug --quiet %* "%%f" || set "STATUS=1"
)
exit /b !STATUS!
