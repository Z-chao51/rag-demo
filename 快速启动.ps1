$ErrorActionPreference = "Stop"

# 这个脚本适合 Windows 面试机，首次运行会在项目目录创建虚拟环境并安装依赖。
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "未找到 Python。请先安装 Python 3.13，并勾选 Add Python to PATH。" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "正在创建项目虚拟环境..." -ForegroundColor Cyan
    python -m venv .venv
}

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
Write-Host "正在检查依赖..." -ForegroundColor Cyan
& $python -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "已创建 .env。请先填写 DEEPSEEK_API_KEY 和 SILICONFLOW_API_KEY，再重新运行脚本。" -ForegroundColor Yellow
    exit 0
}

Write-Host "服务启动后请访问 http://127.0.0.1:8000" -ForegroundColor Green
& $python -m uvicorn app:app --reload
