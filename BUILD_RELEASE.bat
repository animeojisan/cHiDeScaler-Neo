@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "BUILD_EXIT_CODE=0"
set "BUILD_LOG=%~dp0BUILD_RELEASE.log"

>"%BUILD_LOG%" echo cHiDeScaler-Neo release build log
>>"%BUILD_LOG%" echo Started: %DATE% %TIME%
>>"%BUILD_LOG%" echo Source: %~dp0
>>"%BUILD_LOG%" echo.

echo ================================================
echo  cHiDeScaler-Neo Release Build v1.0.0
echo ================================================
echo Build output is also saved to:
echo   %BUILD_LOG%
echo.

where cargo >nul 2>nul
if errorlevel 1 (
  echo [ERROR] cargo was not found.
  echo [ERROR] cargo was not found.>>"%BUILD_LOG%"
  echo Install Rust with rustup, then reopen this window.
  set "BUILD_EXIT_CODE=1"
  goto :done
)

if not exist Cargo.toml (
  echo [ERROR] Cargo.toml was not found in this folder.
  echo [ERROR] Cargo.toml was not found.>>"%BUILD_LOG%"
  set "BUILD_EXIT_CODE=1"
  goto :done
)

for /f "delims=" %%V in ('cargo --version 2^>^&1') do (
  echo %%V
  echo %%V>>"%BUILD_LOG%"
)
echo.

echo [1/3] Formatting source...
echo [1/3] cargo fmt --package chidescaler-neo>>"%BUILD_LOG%"
cargo fmt --package chidescaler-neo >>"%BUILD_LOG%" 2>&1
if errorlevel 1 (
  echo [ERROR] cargo fmt failed.
  set "BUILD_EXIT_CODE=1"
  goto :showlog
)

echo [2/3] Building release executable...
rem Respect an existing Cargo target directory; otherwise build within this source folder.
if defined CARGO_TARGET_DIR (
  set "NEO_TARGET_DIR=%CARGO_TARGET_DIR%"
) else (
  set "NEO_TARGET_DIR=%~dp0target"
)
set "CARGO_TARGET_DIR=%NEO_TARGET_DIR%"
if not exist "%CARGO_TARGET_DIR%" mkdir "%CARGO_TARGET_DIR%" >nul 2>nul

echo CARGO_TARGET_DIR=%CARGO_TARGET_DIR%>>"%BUILD_LOG%"
echo [2/3] cargo build --release --bin chidescaler-neo>>"%BUILD_LOG%"
cargo build --release --bin chidescaler-neo >>"%BUILD_LOG%" 2>&1
if errorlevel 1 (
  echo.
  echo [ERROR] Build failed.
  echo [INFO] Full compiler output is preserved in BUILD_RELEASE.log
  echo [INFO] Temporary Cargo output kept at: %CARGO_TARGET_DIR%
  set "BUILD_EXIT_CODE=1"
  goto :showlog
)

if not exist "%CARGO_TARGET_DIR%\release\chidescaler-neo.exe" (
  echo [ERROR] Release executable was not generated.
  echo [ERROR] Release executable was not generated.>>"%BUILD_LOG%"
  set "BUILD_EXIT_CODE=1"
  goto :showlog
)

echo [3/3] Copying executable to the application folder...
if exist "cHiDeScaler-Neo.exe" copy /y "cHiDeScaler-Neo.exe" "cHiDeScaler-Neo_previous.exe" >nul
copy /y "%CARGO_TARGET_DIR%\release\chidescaler-neo.exe" "cHiDeScaler-Neo.exe" >nul
if errorlevel 1 (
  echo [ERROR] Could not replace cHiDeScaler-Neo.exe.
  echo [ERROR] Could not replace cHiDeScaler-Neo.exe.>>"%BUILD_LOG%"
  echo Close the running application and try again.
  set "BUILD_EXIT_CODE=1"
  goto :done
)

echo [SUCCESS] %~dp0cHiDeScaler-Neo.exe>>"%BUILD_LOG%"
echo.
echo [SUCCESS] %~dp0cHiDeScaler-Neo.exe
echo [INFO] Reusable Cargo output retained at: %CARGO_TARGET_DIR%
goto :done

:showlog
echo.
echo ---------------- compiler log tail ----------------
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$p='%BUILD_LOG%'; if(Test-Path -LiteralPath $p){ Get-Content -LiteralPath $p -Tail 80 }"
echo ---------------------------------------------------

goto :done

:done
echo.>>"%BUILD_LOG%"
>>"%BUILD_LOG%" echo Finished: %DATE% %TIME% exit=%BUILD_EXIT_CODE%
echo.
if "%BUILD_EXIT_CODE%"=="0" (
  echo [PASS] Neo release build completed.
) else (
  echo [FAIL] Neo release build stopped with an error.
  echo [INFO] Send BUILD_RELEASE.log if the failure persists.
)

rem Manual double-click builds must remain visible even if NEO_NO_PAUSE was
rem inherited accidentally. Use /nopause only for scripted builds.
if /I "%~1"=="/nopause" goto :exit
pause

:exit
exit /b %BUILD_EXIT_CODE%

