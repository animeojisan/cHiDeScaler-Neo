@echo off
setlocal EnableExtensions
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_dlssnr_backend.ps1" -Root "%~dp0."
set "BUILD_EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%BUILD_EXIT_CODE%"=="0" echo Build flow stopped with an error. See BUILD_DLSSNR_BACKEND.log.
if not defined NEO_NO_PAUSE pause
exit /b %BUILD_EXIT_CODE%
