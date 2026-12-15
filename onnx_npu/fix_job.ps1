# Fix + video job (queued after the first night results):
#   f1  split stage-2 attention into 4 query chunks (fixes wrong NPU output at 1968 tokens)
#   f2  compile + benchmark the chunked stage-2 graphs on the NPU
#   f3  fox clip, DiT on NPU      f4  cartoon robot clip, DiT on NPU      f5  fox clip, all CPU
#   f6  after the night run ends: re-measure stage 2 on an idle machine, rewrite SUMMARY.md
# Logs: onnx_npu\logs\f*.log   Videos: onnx_npu\videos\
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"
$Gen = Join-Path $PSScriptRoot "gen_video.py"
$Bench = Join-Path $PSScriptRoot "bench_dit_ort.py"

Add-Type -Namespace KeepAwake3 -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake3.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

function Step($name, [string[]]$pyArgs) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s)  python $($pyArgs -join ' ') ===" | Out-File $log -Encoding utf8
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    & $Py @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
    $lines | Out-File $log -Append -Encoding utf8
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
}

Step "f1_chunk_s2"   @((Join-Path $PSScriptRoot "chunk_attention.py"), "--stage", "2", "--chunks", "4")
Step "f2_qnn_c_s2"   @($Bench, "--ep", "qnn", "--variant", "c", "--stages", "2")
Step "f3_fox_npu"    @($Gen, "--dit", "npu", "--name", "fox", "--prompt", "A red fox trotting through fresh snow at sunrise")
Step "f4_toon_npu"   @($Gen, "--dit", "npu", "--name", "toon", "--prompt", "A cheerful cartoon robot waving hello in a colorful workshop, 3D animation style")
Step "f5_fox_cpu"    @($Gen, "--dit", "cpu", "--name", "fox", "--prompt", "A red fox trotting through fresh snow at sunrise")

# wait (max 5 h) for the overnight benchmark to finish, then a clean stage-2 re-measure
$night = Join-Path $Logs "night.log"
$deadline = (Get-Date).AddHours(5)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $night) -and ((Get-Content $night -Raw) -match "finished")) { break }
    Start-Sleep -Seconds 60
}
Step "f6_qnn_c_s2_clean" @($Bench, "--ep", "qnn", "--variant", "c", "--stages", "2")
Step "f7_summary"        @((Join-Path $PSScriptRoot "summarize.py"))
"fix job finished $(Get-Date -Format s)" | Out-File (Join-Path $Logs "fix_job.log") -Encoding utf8
[KeepAwake3.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
