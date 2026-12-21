@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

if /i "%~1"=="--help" goto :help

:: Chi mo web bang mo hinh da luu, khong chay lai thuc nghiem.
for %%F in (
    "app\models\scaler.joblib"
    "app\models\pca_svd.joblib"
    "app\models\pam_k7.joblib"
    "app\models\kmeans_k7.joblib"
    "app\models\kmeans_raw_k7.joblib"
    "app\models\rf_moc_tren.joblib"
    "results\bang\bang_truoc_sau.csv"
    "results\bang\benchmark_results.json"
) do (
    if not exist "%%~F" (
        echo [LOI] Ban tai ve thieu tep: %%~F
        echo Can tai du app/models va results tu kho ma nguon.
        goto :fail
    )
)

set "PY_CMD="
set "REQ_CHECK=import fastapi,uvicorn,numpy,pandas,scipy,sklearn,joblib,psutil,matplotlib"

:: 1. Uu tien .venv rieng trong thu muc du an neu hoat dong tot va du thu vien
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "%REQ_CHECK%" >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=.venv\Scripts\python.exe"
        goto :run_app
    )
)

:: 2. Thu tim Python co san tren may da cai du thu vien (tranh cai lai neu may da co san)
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "python"
) do (
    if not defined PY_CMD (
        if exist "%%~P" (
            "%%~P" -c "%REQ_CHECK%" >nul 2>&1
            if not errorlevel 1 set "PY_CMD=%%~P"
        ) else if /i "%%~P"=="python" (
            python -c "%REQ_CHECK%" >nul 2>&1
            if not errorlevel 1 set "PY_CMD=python"
        )
    )
)
if defined PY_CMD goto :run_app

:: 3. Chua co moi truong du thu vien: tim Python goc de tao .venv rieng trong du an (khong dung vao Laragon/LMNM)
set "BASE_PY="
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
) do (
    if not defined BASE_PY (
        if exist "%%~P" (
            "%%~P" -c "import sys" >nul 2>&1
            if not errorlevel 1 set "BASE_PY=%%~P"
        )
    )
)
if not defined BASE_PY (
    for /f "delims=" %%I in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        if not defined BASE_PY set "BASE_PY=%%I"
    )
)
if not defined BASE_PY (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined BASE_PY (
            "%%I" -c "import sys" >nul 2>&1
            if not errorlevel 1 set "BASE_PY=%%I"
        )
    )
)

if not defined BASE_PY (
    echo [LOI] Khong tim thay Python 3.11+ tren may.
    goto :fail
)

set "NEED_CREATE=0"
if not exist ".venv\Scripts\python.exe" (
    set "NEED_CREATE=1"
) else (
    ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
    if errorlevel 1 set "NEED_CREATE=1"
)

if "%NEED_CREATE%"=="1" (
    echo [1/2] Dang tao moi truong ao rieng .venv tu "%BASE_PY%" ...
    "%BASE_PY%" -m venv --clear .venv
    if errorlevel 1 goto :fail
)

".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m ensurepip --upgrade
    if errorlevel 1 goto :fail
)

echo [2/2] Dang cai thu vien vao .venv rieng (khong dung vao Python he thong)...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

set "PY_CMD=.venv\Scripts\python.exe"

:run_app
echo [MO WEB] Nap mo hinh co san. Khong huan luyen lai 10 seeds.
if /i "%PY_CMD%"=="python" (
    python app\main.py %*
) else (
    "%PY_CMD%" app\main.py %*
)
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo [LOI] Khong khoi chay duoc ung dung Web DA-14.
echo Hay thu chay thu cong bang moi truong ao rieng trong thu muc du an:
echo     python -m venv .venv
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
echo     .venv\Scripts\python.exe app\main.py
echo.
pause
exit /b 1

:help
echo Sau khi clone, bam dup CHAY_WEB.bat de mo ung dung.
echo File nay chi nap mo hinh va ket qua co san, khong chay lai 10 seeds.
echo Lan dau can Python va Internet de cai thu vien, tai du lieu neu thieu.
echo Khong can chay CHAY_TAT_CA.bat de xem web.
exit /b 0
