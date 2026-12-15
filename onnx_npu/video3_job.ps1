# Hybrid video run: DiT stages 0+1 on the Hexagon NPU (fp16), stage 2 on the CPU (exact fp32
# ONNX), text encoders / SSD-1B / VAE fp32 on the CPU.  Videos: onnx_npu\videos\
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"
$Gen = Join-Path $PSScriptRoot "gen_video.py"

Add-Type -Namespace KeepAwake6 -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake6.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

function Step($name, [string[]]$pyArgs) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s)  python $($pyArgs -join ' ') ===" | Out-File $log -Encoding utf8
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    & $Py @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
    $lines | Out-File $log -Append -Encoding utf8
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
}

Step "h1_fox_hybrid"  @($Gen, "--dit", "npu", "--name", "fox", "--prompt", "A red fox trotting through fresh snow at sunrise")
Step "h2_toon_hybrid" @($Gen, "--dit", "npu", "--name", "toon", "--prompt", "A cheerful cartoon robot waving hello in a colorful workshop, 3D animation style")
"video3 job finished $(Get-Date -Format s)" | Out-File (Join-Path $Logs "video3_job.log") -Encoding utf8
[KeepAwake6.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
