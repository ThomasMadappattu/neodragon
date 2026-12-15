# Neodragon DiT -> ONNX -> Hexagon NPU experiment.
# Run from anywhere:   powershell -ExecutionPolicy Bypass -File onnx_npu\run_onnx_npu.ps1 [-Step all|setup|export|cpu|qnn]
# Every step logs to onnx_npu\logs\<step>.log
param([string]$Step = "all")

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONUNBUFFERED = "1"

$ExportPy = Join-Path $Root ".venv\Scripts\python.exe"          # has torch 2.9 (CPU)
# native ARM64 Python for QNN: set ARM64_PYTHON=C:\path\to\python.exe, else the python on PATH
$Arm64Base = if ($env:ARM64_PYTHON) { $env:ARM64_PYTHON } else { (Get-Command python -ErrorAction SilentlyContinue).Source }
$QnnPy = Join-Path $Root ".venv-qnn\Scripts\python.exe"

function Run-Logged($name, [scriptblock]$block) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s) ===" | Out-File $log -Encoding utf8
    & $block 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Tee-Object -FilePath $log -Append
}

if ($Step -in @("all", "setup")) {
    Run-Logged "setup" {
        & $ExportPy -c "import platform, sys, torch; print('export python', sys.version, platform.machine(), 'torch', torch.__version__)"
        & $ExportPy -m pip install --disable-pip-version-check diffusers einops onnx huggingface_hub safetensors
        if (-not (Test-Path $QnnPy)) { & $Arm64Base -m venv (Join-Path $Root ".venv-qnn") }
        & $QnnPy -c "import platform, sys; print('qnn python', sys.version, platform.machine())"
        & $QnnPy -m pip install --disable-pip-version-check onnxruntime-qnn numpy
        & $QnnPy -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
    }
}
if ($Step -in @("all", "export")) {
    Run-Logged "export" { & $ExportPy (Join-Path $PSScriptRoot "export_dit_onnx.py") }
}
if ($Step -in @("all", "cpu")) {
    Run-Logged "bench_cpu" { & $QnnPy (Join-Path $PSScriptRoot "bench_dit_ort.py") --ep cpu }
}
if ($Step -in @("all", "qnn")) {
    Run-Logged "bench_qnn" { & $QnnPy (Join-Path $PSScriptRoot "bench_dit_ort.py") --ep qnn }
}
