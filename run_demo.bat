@echo off
title Olist Delivery Risk Workbench - Group 6
cd /d "%~dp0"
if exist "C:\Users\Pc\AppData\Local\Programs\Python\Python313\python.exe" (
    "C:\Users\Pc\AppData\Local\Programs\Python\Python313\python.exe" app\demo_server.py
) else (
    python app\demo_server.py
)
pause
