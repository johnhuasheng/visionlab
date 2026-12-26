@echo off
rem Usage: build_exe.bat [-WithPaddle]
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_exe.ps1" %*
echo.
pause
