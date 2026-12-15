# Safety net: waits for the night run AND the fix job to finish (NPU idle), then re-renders
# any NPU video that is missing and rewrites SUMMARY.md. Logs: onnx_npu\logs\z*.log
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
$Vids = Join-Path $PSScriptRoot "videos"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"
$Gen = Join-Path $PSScriptRoot "gen_video.py"
$Bench = Join-Path $PSScriptRoot "bench_dit_ort.py"

Add-Type -Namespace KeepAwake4 -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake4.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

function Step($name, [string[]]$pyArgs) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s)  python $($pyArgs -join ' ') ===" | Out-File $log -Encoding utf8
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    & $Py @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
    $lines | Out-File $log -Append -Encoding utf8
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
}
function Done($file, $pattern) {
    $p = Join-Path $Logs $file
    (Test-Path $p) -and ((Get-Content $p -Raw) -match $pattern)
}
function HasVideo($name) {
    (Test-Path (Join-Path $Vids "$name.mp4")) -or (Test-Path (Join-Path $Vids "$name.gif"))
}

$deadline = (Get-Date).AddHours(8)
while ((Get-Date) -lt $deadline) {
    if ((Done "night.log" "finished") -and (Done "fix_job.log" "finished")) { break }
    Write-Host "$(Get-Date -Format T) waiting for the night run and fix job..."
    Start-Sleep -Seconds 120
}

# make sure every chunked stage-2 NPU context exists (compiles sequentially on an idle NPU)
if (-not (Done "f6_qnn_c_s2_clean.log" "DiT call")) {
    Step "z1_qnn_c_s2" @($Bench, "--ep", "qnn", "--variant", "c", "--stages", "2")
}
if (-not (HasVideo "fox_npu"))  { Step "z2_fox_npu"  @($Gen, "--dit", "npu", "--name", "fox",  "--prompt", "A red fox trotting through fresh snow at sunrise") }
if (-not (HasVideo "toon_npu")) { Step "z3_toon_npu" @($Gen, "--dit", "npu", "--name", "toon", "--prompt", "A cheerful cartoon robot waving hello in a colorful workshop, 3D animation style") }
if (-not (HasVideo "fox_cpu"))  { Step "z4_fox_cpu"  @($Gen, "--dit", "cpu", "--name", "fox",  "--prompt", "A red fox trotting through fresh snow at sunrise") }
Step "z5_summary" @((Join-Path $PSScriptRoot "summarize.py"))
"final job finished $(Get-Date -Format s)" | Out-File (Join-Path $Logs "final_job.log") -Encoding utf8
[KeepAwake4.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
