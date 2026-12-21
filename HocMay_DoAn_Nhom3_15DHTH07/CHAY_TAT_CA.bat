@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if /i "%~1"=="--help" goto :huong_dan

set "PY_EXE=.venv\Scripts\python.exe"
set "BUOC=Chuan bi Python"

rem Gioi han so luong de bot ton RAM khi tinh toan.
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"

rem Tim Python 3.12 tro len truoc khi xoa/tao lai .venv de tranh xung dot.
set "BASE_PY="
py -3.12 -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=py -3.12"
    goto :tao_venv
)
py -3.13 -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=py -3.13"
    goto :tao_venv
)
py -3 -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=py -3"
    goto :tao_venv
)
python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=python"
    goto :tao_venv
)
echo Can cai Python 3.12 tro len, sau do chay lai file nay.
goto :loi

:tao_venv
if exist ".venv" (
    echo Dang xoa .venv cu de tranh xung dot...
    rmdir /s /q ".venv"
)
if exist ".venv" (
    echo Khong xoa duoc thu muc .venv. Hay dong cac chuong trinh dang dung .venv roi chay lai.
    goto :loi
)
echo Dang tao moi truong ao .venv bang %BASE_PY%...
%BASE_PY% -m venv .venv
if errorlevel 1 goto :loi

:kiem_tra_python
"%PY_EXE%" -c "import sys; sys.exit(sys.version_info < (3, 12))"
if errorlevel 1 goto :loi
"%PY_EXE%" -m pip --version >nul 2>&1
if not errorlevel 1 goto :cai_thu_vien
"%PY_EXE%" -m ensurepip --upgrade
if errorlevel 1 goto :loi

:cai_thu_vien
set "BUOC=Cai thu vien"
echo.
echo [1/5] Cai thu vien trong requirements.txt...
"%PY_EXE%" -m pip install -r requirements.txt
if errorlevel 1 goto :loi

set "BUOC=Kiem thu"
echo.
echo [2/5] Kiem thu thuat toan va ung dung...
"%PY_EXE%" -m pytest tests -v
if errorlevel 1 goto :loi

set "BUOC=Chay thuc nghiem"
echo.
echo [3/5] Chay day du 10 seeds va Ward. Buoc nay co the mat nhieu thoi gian.
"%PY_EXE%" experiments\chay.py --tat-ca --workers 1
if errorlevel 1 goto :loi

set "BUOC=Ve hinh"
echo.
echo [4/5] Sinh cac bieu do trong bao cao...
"%PY_EXE%" analysis\ve_hinh.py
if errorlevel 1 goto :loi

set "BUOC=Mo ung dung"
echo.
echo Ket qua: %CD%\results
echo Mo hinh: %CD%\app\models
echo [5/5] Mo ung dung web. Nhan Ctrl+C de dung server.
"%PY_EXE%" app\main.py
if errorlevel 1 goto :loi
exit /b 0

:loi
echo.
echo [LOI] Dung tai buoc: %BUOC%
echo Xem thong bao loi o phia tren. Cac buoc tiep theo chua duoc chay.
pause
exit /b 1

:huong_dan
echo Bam dup CHAY_TAT_CA.bat de chay lan luot:
echo   1. Chuan bi .venv va cai thu vien.
echo   2. Chay pytest.
echo   3. Chay thuc nghiem day du 10 seeds, workers=1.
echo   4. Sinh hinh bao cao.
echo   5. Mo ung dung web.
echo.
echo Neu chi muon mo web da co ket qua, dung CHAY_WEB.bat.
exit /b 0