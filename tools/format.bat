@echo off
rem Formats all sources (clang-format + layout fix-up, see AGENTS.md). Usage: tools\format.bat

setlocal

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH (
    echo Could not find a Visual Studio installation with the C++ tools.
    exit /b 1
)
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

cd /d "%~dp0.."
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=windows-debug"

cmake --preset %PRESET% || exit /b 1
cmake --build --preset %PRESET% --target format || exit /b 1
