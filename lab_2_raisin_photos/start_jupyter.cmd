@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "LAB_PYTHON=.venv\Scripts\python.exe"
if not exist "%LAB_PYTHON%" (
    python -m venv .venv
    if errorlevel 1 goto failed
)

"%LAB_PYTHON%" -c "import jupyterlab, ipykernel, numpy, PIL, pandas, sklearn, matplotlib, joblib" >nul 2>&1
if errorlevel 1 (
    "%LAB_PYTHON%" -m pip --disable-pip-version-check install -r requirements.txt
    if errorlevel 1 goto failed
)

"%LAB_PYTHON%" -m jupyterlab --ServerApp.ip=127.0.0.1 raisin_photo_classification.ipynb
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo The notebook could not start. See the error above.
pause
popd
exit /b 1
