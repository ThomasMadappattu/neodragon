# Overnight Neodragon DiT benchmark: NPU fp16, CPU, NPU w8a16 (2 variants), Adreno GPU.
# Each step logs to onnx_npu\logs\<step>.log; a failing step does not stop the rest.
# Final table: onnx_npu\logs\SUMMARY.md
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$env:PYTHONUNBUFFERED = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"
$Bench = Join-Path $PSScriptRoot "bench_dit_ort.py"
$Quant = Join-Path $PSScriptRoot "quantize_qdq.py"

# keep the machine awake while this runs (no admin needed)
Add-Type -Namespace KeepAwake -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

function Step($name, [string[]]$pyArgs) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s)  python $($pyArgs -join ' ') ===" | Out-File $log -Encoding utf8
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    & $Py @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
    $lines | Out-File $log -Append -Encoding utf8
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
}

"night run started $(Get-Date -Format s)" | Out-File (Join-Path $Logs "night.log") -Encoding utf8
Step "n1_qnn_fp16"   @($Bench, "--ep", "qnn", "--stages", "0,1,2")
Step "n2_cpu_fp32"   @($Bench, "--ep", "cpu", "--stages", "0,1,2")
Step "n3_pip_onnx"   @("-m", "pip", "install", "--disable-pip-version-check", "onnx")
Step "n4_quant_q8c"  @($Quant, "--tag", "q8c", "--per_channel")
Step "n5_qnn_q8c"    @($Bench, "--ep", "qnn", "--variant", "q8c", "--stages", "0,1,2")
Step "n6_quant_q8t"  @($Quant, "--tag", "q8t")
Step "n7_qnn_q8t"    @($Bench, "--ep", "qnn", "--variant", "q8t", "--stages", "0,1,2")
Step "n8_gpu_fp"     @($Bench, "--ep", "qnn_gpu", "--stages", "0,1,2")
Step "n9_summary"    @((Join-Path $PSScriptRoot "summarize.py"))
"night run finished $(Get-Date -Format s)" | Out-File (Join-Path $Logs "night.log") -Append -Encoding utf8
[KeepAwake.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
