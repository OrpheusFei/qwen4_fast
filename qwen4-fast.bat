@echo off
rem =====================================================================
rem  qwen4_fast :: Qwen4-35B-A3B vision local service manager
rem  ASCII-only on purpose: must parse under ANY console code page.
rem  One fixed port (VRAM-exclusive): http://0.0.0.0:8088
rem  Tiers: GPU vision tower vs CPU vision tower (zero VRAM), mutex.
rem  Self-contained: bin\ engine + tools\ serve.py + models\ weights.
rem =====================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not exist "log" mkdir "log"

set "HOST=0.0.0.0"
set "PORT=8088"
set "URL=http://127.0.0.1:%PORT%"
set "PY=%~dp0.venv\Scripts\python.exe"
set "EXE=%~dp0bin\qwen4_fast_iq_vision.exe"
set "SERVE=%~dp0tools\serve.py"
set "MODELS=%~dp0models"
set "MMPROJ=%~dp0models\mmproj-F16.gguf"
set "LOG=log\qwen4-vision.log"
set "MODEF=log\current-mode.txt"
rem  hidden-launch wrapper lives in TEMP, never in this folder
set "LAU=%TEMP%\qwen4-vision.run.cmd"
set "APIKEY=sk-qwen4-f01b6fc383ab9fa2ed884c57"

set "ACT=%~1"
if /i "%ACT%"=="" goto menu
if /i "%ACT%"=="startgpu" (call :do_startgpu & goto :end)
if /i "%ACT%"=="startcpu" (call :do_startcpu & goto :end)
if /i "%ACT%"=="watch"    (call :do_watch    & goto :end)
if /i "%ACT%"=="stop"     (call :do_stop     & goto :end)
echo [x] usage: qwen4-fast.bat [startgpu ^| startcpu ^| watch ^| stop]
goto :end

:menu
call :show_state
echo.
echo      [1] start GPU vision   [2] start CPU vision   [3] watch   [4] stop   [0] quit
set "OP="
set /p "OP=  choice> "
if "%OP%"=="1" (call :do_startgpu & goto menu)
if "%OP%"=="2" (call :do_startcpu & goto menu)
if "%OP%"=="3" (call :do_watch    & goto menu)
if "%OP%"=="4" (call :do_stop     & goto menu)
if "%OP%"=="0" exit /b 0
goto menu

:show_state
call :pidany %PORT%
if not defined PID (echo [i] port %PORT%: stopped & exit /b 0)
set "MD=?"
if exist "%MODEF%" set /p MD=<"%MODEF%"
echo [i] port %PORT%: !MD! running  pid=!PID!  %URL%  key=!APIKEY!
exit /b 0

rem ============================ start ================================
:do_startgpu
call :mutex_stop
call :write_wrapper gpu
if not exist "%LOG%" type nul > "%LOG%"
echo [*] starting GPU vision on port %PORT% ...
powershell -NoProfile -Command "Start-Process -FilePath '%LAU%' -WindowStyle Hidden"
if errorlevel 1 (echo [x] launch failed & exit /b 1)
call :waitport %PORT% 60
call :recheck %PORT%
exit /b 0

:do_startcpu
call :mutex_stop
call :write_wrapper cpu
if not exist "%LOG%" type nul > "%LOG%"
echo [*] starting CPU vision on port %PORT% ...
powershell -NoProfile -Command "Start-Process -FilePath '%LAU%' -WindowStyle Hidden"
if errorlevel 1 (echo [x] launch failed & exit /b 1)
call :waitport %PORT% 60
call :recheck %PORT%
exit /b 0

:write_wrapper
set "WMODE=%~1"
set "VFLAG="
if /i "%WMODE%"=="cpu" set "VFLAG= --vision-cpu"
>  "%LAU%" echo @echo off
>> "%LAU%" echo cd /d "%CD%"
>> "%LAU%" echo echo !WMODE! ^> "%MODEF%"
set "EXES=!EXE:\=/!"
set "MODELSS=!MODELS:\=/!"
set "MMPROJS=!MMPROJ:\=/!"
>> "%LAU%" echo "%PY%" "%SERVE%" --models-dir "%MODELS%" --track ud_iq4_xs --host %HOST% --port %PORT% --api-key %APIKEY% --engine-cmd "!EXES! --model !MODELSS!/ud_iq4_xs/qwen4_ud_iq4xs.q4iq --ple-gguf !MODELSS!/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --dflash !MODELSS!/iq3_xxs/dflash2_q4.q4iq --max-seq 524288 --kv int8 --kv-stream --kv-stream-slots 49152 --mmproj !MMPROJS!!VFLAG! --serve-stdin" ^>^>"%LOG%" 2^>^&1
exit /b 0

rem ======================= stop / mutex ================================
:do_stop
call :pidany %PORT%
if defined PID (
  echo [*] stopping pid !PID! ...
  taskkill /pid !PID! /t /f >nul 2>&1
  ping -n 3 127.0.0.1 >nul
  call :pidany %PORT%
  if defined PID (echo [!] still listening on %PORT%) else (echo [ok] stopped)
) else (echo [=] stopped)
exit /b 0

:mutex_stop
call :pidany %PORT%
if not defined PID exit /b 0
echo [*] mutex: stopping the running tier first ...
taskkill /pid !PID! /t /f >nul 2>&1
ping -n 3 127.0.0.1 >nul
exit /b 0

rem ============================= watch ================================
:do_watch
call :pidany %PORT%
if not defined PID (echo [=] nothing running - use 1 or 2 to start & exit /b 0)
echo [*] watching port %PORT%  log: %LOG%   ^(Q + Enter leaves, server keeps running^)
:wl
cls
call :show_state
echo  log: %LOG%   ^(auto refresh 3s ^| press Q + Enter to exit^)
echo --------------------------------------------------------------------
powershell -NoProfile -Command "Get-Content -LiteralPath '%CD%\%LOG%' -Tail 20 -EA 0"
echo --------------------------------------------------------------------
choice /c:ZQ /n /t:3 /d:Z >nul
if errorlevel 2 exit /b 0
call :pidany %PORT%
if not defined PID (echo. & echo [=] server exited & pause & exit /b 0)
goto wl

rem ======================= helpers =====================================
:waitport
set "WP=%1"
set "WN=%2"
set /a N=0
:wu
ping -n 3 127.0.0.1 >nul
call :pidany %WP%
if defined PID goto sup
set /a N+=1
if !N! lss %WN% goto wu
echo [!] not listening after ~%WN% checks, log tail:
powershell -NoProfile -Command "Get-Content -LiteralPath '%CD%\%LOG%' -Tail 15 -EA 0" 2>nul
exit /b 0
:sup
echo [ok] ready  pid=!PID!  %URL%
exit /b 0

:recheck
ping -n 6 127.0.0.1 >nul
call :pidany %1
if defined PID exit /b 0
echo [!] port came up then died, log tail:
powershell -NoProfile -Command "Get-Content -LiteralPath '%CD%\%LOG%' -Tail 15 -EA 0" 2>nul
exit /b 1

:pidany
set "PID="
for /f "tokens=5" %%p in ('netstat -ano -p tcp ^| findstr /c:":%1 " ^| findstr /c:"LISTENING"') do set "PID=%%p"
exit /b 0

:end
echo.
pause
exit /b 0