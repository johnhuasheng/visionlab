<#
  VisionLab 安装脚本。只在本工程目录内创建文件（.tools、.venv），不修改系统 Python 与显卡驱动。
  参数：
    -Mirror     使用国内镜像（清华 PyPI、阿里云 PyTorch）
    -Cpu        强制安装 CPU 版
    -NoPaddle   不安装 PaddleOCR，只使用内置的 RapidOCR
    -Dev        同时安装测试与打包工具
#>
param([switch]$Mirror, [switch]$Cpu, [switch]$NoPaddle, [switch]$Dev)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root '.tools'
$Venv = Join-Path $Root '.venv'
$Windows = $env:OS -eq 'Windows_NT'
$Python = if ($Windows) { Join-Path $Venv 'Scripts\python.exe' } else { Join-Path $Venv 'bin/python' }
$Index = if ($Mirror) { 'https://pypi.tuna.tsinghua.edu.cn/simple' } else { 'https://pypi.org/simple' }

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host "`n[错误] $text" -ForegroundColor Red; exit 1 }
function Run($exe, [string[]]$arguments, $message) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Fail $message }
}

function Get-Uv {
    $found = Get-Command uv -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    $exe = Join-Path $Tools 'uv.exe'
    if (Test-Path $exe) { return $exe }
    # uv 的 wheel 内含单文件程序。从 PyPI 或镜像的索引页取得地址与 SHA256，校验后解压到工程目录
    New-Item -ItemType Directory -Force $Tools | Out-Null
    $page = (Invoke-WebRequest -UseBasicParsing "$Index/uv/").Content
    $links = [regex]::Matches($page, 'href="([^"]*/uv-(\d+\.\d+\.\d+)-py3-none-win_amd64\.whl)#sha256=([0-9a-f]{64})"')
    if ($links.Count -eq 0) { Fail '无法从软件源找到 uv 安装包' }
    $best = $links | Sort-Object { [version]$_.Groups[2].Value } | Select-Object -Last 1
    $url = [Uri]::new([Uri]"$Index/uv/", $best.Groups[1].Value).AbsoluteUri
    $zip = Join-Path $Tools 'uv.zip'
    Invoke-WebRequest -UseBasicParsing $url -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $best.Groups[3].Value) { Remove-Item $zip; Fail 'uv 安装包校验失败，请重新运行' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $entry = $archive.Entries | Where-Object { $_.Name -eq 'uv.exe' } | Select-Object -First 1
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $exe, $true)
    } finally { $archive.Dispose() }
    Remove-Item $zip
    return $exe
}

function Get-Gpu {
    # 只读取信息，不改动驱动
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    # 不能接 Select-Object -First 1：PowerShell 5.1 会提前终止 nvidia-smi，使 $LASTEXITCODE 变为 -1
    $line = @(& $smi.Source --query-gpu=name,driver_version --format=csv,noheader 2>$null)[0]
    if ($LASTEXITCODE -ne 0 -or -not $line) { return $null }
    $name, $driver = $line -split ',\s*'
    return @{ Name = $name; Driver = $driver }
}

Write-Host 'VisionLab 智能工业视觉检测系统 安装程序'
if ($Windows -and -not [Environment]::Is64BitOperatingSystem) { Fail '需要 64 位 Windows' }

Step '检查显卡'
$gpu = Get-Gpu
$useGpu = $false
if ($Cpu) { Write-Host '已指定安装 CPU 版' }
elseif (-not $gpu) { Write-Host '未检测到 NVIDIA 显卡驱动，将安装 CPU 版' }
else {
    Write-Host "显卡：$($gpu.Name)，驱动 $($gpu.Driver)"
    if ([version]($gpu.Driver + '.0') -ge [version]'528.33.0') { $useGpu = $true }
    else {
        Write-Host '驱动版本过低，CUDA 12 需要 528.33 或更高。本程序不会改动驱动，将先安装 CPU 版。' -ForegroundColor Yellow
        Write-Host '如需使用 GPU，请自行从联想或 NVIDIA 官网更新驱动后重新运行安装。' -ForegroundColor Yellow
    }
}
$drive = Get-PSDrive -Name (Split-Path -Qualifier $Root -ErrorAction SilentlyContinue).TrimEnd(':') -ErrorAction SilentlyContinue
$need = if ($useGpu) { 14 } else { 7 }
if ($drive -and $drive.Free / 1GB -lt $need) { Fail ("磁盘空间不足：需要约 {0} GB，剩余 {1:N1} GB" -f $need, ($drive.Free / 1GB)) }

Step '准备安装工具'
$uv = Get-Uv
Write-Host "uv：$uv"
$env:UV_CACHE_DIR = Join-Path $Tools 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python'
$env:UV_LINK_MODE = 'copy'
$env:UV_HTTP_TIMEOUT = '300'

Step '创建独立的 Python 3.12 环境'
if (Test-Path $Python) { Write-Host '已存在 .venv，将在其中更新依赖' }
else {
    & $uv venv $Venv --python 3.12
    if ($LASTEXITCODE -ne 0) { Fail '无法准备 Python 3.12（默认从 GitHub 下载）。网络受限时，请先从 python.org 安装 Python 3.12，再重新运行本程序。' }
}

Step '安装 PyTorch 与 ONNX Runtime'
$variant = if ($useGpu) { 'cu126' } else { 'cpu' }
$req = Join-Path $Root "requirements/torch-$variant.txt"
$override = Join-Path $Root 'requirements/overrides.txt'
$common = @('pip', 'install', '--python', $Python, '--index-url', $Index)
$torch = if ($Mirror) { @('--find-links', "https://mirrors.aliyun.com/pytorch-wheels/$variant") }
         else { @('--extra-index-url', "https://download.pytorch.org/whl/$variant", '--index-strategy', 'unsafe-best-match') }
Run $uv ($common + $torch + @('-r', $req)) 'PyTorch 安装失败。请检查网络后重新运行，已下载的部分会继续使用；国内网络可改用 install.bat -Mirror。'

Step '安装其余依赖'
$base = Join-Path $Root 'requirements/base.txt'
if ($NoPaddle) {
    $base = Join-Path $Tools 'base-nopaddle.txt'
    Get-Content (Join-Path $Root 'requirements/base.txt') -Encoding UTF8 | Where-Object { $_ -notmatch '^paddle' } | Set-Content $base -Encoding UTF8
}
$list = @('-r', $base)
if ($Dev) { $list += @('-r', (Join-Path $Root 'requirements/dev.txt')) }
Run $uv ($common + $list + @('--override', $override)) '依赖安装失败，请检查网络后重新运行。'

Step '检查安装结果'
$env:PYTHONUTF8 = '1'
Push-Location $Root
try { & $Python -m visionlab --self-test } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { Fail '自检未通过，请把上面的输出发给开发者。' }
if (-not $NoPaddle) {
    Step '下载 PaddleOCR 模型'
    Push-Location $Root
    try { & $Python -m visionlab --download-ocr } finally { Pop-Location }
    if ($LASTEXITCODE -ne 0) { Write-Host 'PaddleOCR 模型没有下载成功，暂时使用内置的 RapidOCR。以后首次识别文字时会再次尝试。' -ForegroundColor Yellow }
}
Write-Host "`n安装完成。双击 start.bat 启动软件。" -ForegroundColor Green
