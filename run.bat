@echo off
setlocal
set CONDA_PATH=C:\Users\Bady\anaconda3\Scripts\conda.exe
set ENV_PATH=c:\Users\Bady\Documents\Projekty\DetectionCamera\.conda
set SCRIPT_PATH=c:\Users\Bady\Documents\Projekty\DetectionCamera\main.py
%CONDA_PATH% run -p %ENV_PATH% python %SCRIPT_PATH%
