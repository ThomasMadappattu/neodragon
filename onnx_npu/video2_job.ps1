# Clean video run (replaces the stuck fix/final jobs):
#   g0  pip install accelerate (lower peak RAM while loading)
#   g1  compile + check the chunked stage-2 DiT on the idle NPU (correctness number for stage 2)
#   g2  fox clip, DiT on NPU, everything else fp32 on CPU
#   g3  cartoon robot clip, same setup
#   g4  rewrite SUMMARY.md
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"
$Gen = Join-Path $PSScriptRoot "gen_video.py"
$Bench = Join-Path $PSScriptRoot "bench_dit_ort.py"

Add-Type -Namespace KeepAwake5 -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake5.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

function Step($name, [string[]]$pyArgs) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s)  python $($pyArgs -join ' ') ===" | Out-File $log -Encoding utf8
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    & $Py @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
    $lines | Out-File $log -Append -Encoding utf8
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
}

Step "g0_pip_accelerate" @("-m", "pip", "install", "--disable-pip-version-check", "accelerate")
Step "g1_qnn_c_s2"       @($Bench, "--ep", "qnn", "--variant", "c", "--stages", "2")
Step "g2_fox_npu"        @($Gen, "--dit", "npu", "--name", "fox", "--prompt", "A red fox trotting through fresh snow at sunrise")
Step "g3_toon_npu"       @($Gen, "--dit", "npu", "--name", "toon", "--prompt", "A cheerful cartoon robot waving hello in a colorful workshop, 3D animation style")
Step "g4_summary"        @((Join-Path $PSScriptRoot "summarize.py"))
"video2 job finished $(Get-Date -Format s)" | Out-File (Join-Path $Logs "video2_job.log") -Encoding utf8
[KeepAwake5.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
