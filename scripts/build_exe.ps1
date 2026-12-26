<#
  打包为 Windows 程序，输出到 dist\VisionLab。
    -WithPaddle   同时打包 PaddleOCR（体积明显增大；默认使用 RapidOCR）
#>
param([switch]$WithPaddle)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
$Root = Split-Path -Parent $PSScriptRoot
$Windows = $env:OS -eq 'Windows_NT'
$Python = if ($Windows) { Join-Path $Root '.venv\Scripts\python.exe' } else { Join-Path $Root '.venv/bin/python' }
if (-not (Test-Path $Python)) { Write-Host '[错误] 请先运行 install.bat -Dev' -ForegroundColor Red; exit 1 }
& $Python -c 'import PyInstaller'
if ($LASTEXITCODE -ne 0) { Write-Host '[错误] 缺少打包工具，请运行 install.bat -Dev' -ForegroundColor Red; exit 1 }

$env:VISIONLAB_WITH_PADDLE = if ($WithPaddle) { '1' } else { '0' }
$env:PYTHONUTF8 = '1'
Push-Location $Root
try {
    & $Python -m PyInstaller packaging/visionlab.spec --noconfirm --distpath dist --workpath build
    if ($LASTEXITCODE -ne 0) { Write-Host '[错误] 打包失败' -ForegroundColor Red; exit 1 }
    Write-Host "`n==> 检查打包结果" -ForegroundColor Cyan
    $name = if ($Windows) { 'VisionLab-console.exe' } else { 'VisionLab-console' }
    & (Join-Path $Root "dist/VisionLab/$name") --self-test
    if ($LASTEXITCODE -ne 0) { Write-Host '[错误] 打包后的程序自检未通过' -ForegroundColor Red; exit 1 }
} finally { Pop-Location }
Write-Host "`n打包完成：dist\VisionLab\VisionLab.exe（需要整个文件夹一起分发）" -ForegroundColor Green
