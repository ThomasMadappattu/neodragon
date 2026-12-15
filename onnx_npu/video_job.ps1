# Queued Neodragon video generation. Waits until the overnight benchmark has finished its
# timed CPU baseline (step n2) so the numbers stay clean, then:
#   v0  installs native ARM64 PyTorch + diffusers/transformers into .venv-qnn
#   v1  fox clip, DiT on the Hexagon NPU      (49 frames, 320x512)
#   v2  same prompt/seed, everything on CPU   (reference)
#   v3  cartoon clip, DiT on the NPU
# Logs: onnx_npu\logs\v*.log   Videos: onnx_npu\videos\
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"
$Gen = Join-Path $PSScriptRoot "gen_video.py"

Add-Type -Namespace KeepAwake2 -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake2.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

function Step($name, [string[]]$pyArgs) {
    $log = Join-Path $Logs "$name.log"
    "=== $name  $(Get-Date -Format s)  python $($pyArgs -join ' ') ===" | Out-File $log -Encoding utf8
    Write-Host "`n>>> $name" -ForegroundColor Cyan
    & $Py @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
    $lines | Out-File $log -Append -Encoding utf8
    "=== exit $LASTEXITCODE  $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
}

# wait (max 2 h) for the night run's CPU baseline to finish
$gate = Join-Path $Logs "n2_cpu_fp32.log"
$deadline = (Get-Date).AddHours(2)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $gate) -and ((Get-Content $gate -Raw) -match "=== exit")) { break }
    Write-Host "$(Get-Date -Format T) waiting for the CPU baseline (n2) to finish..."
    Start-Sleep -Seconds 60
}

Step "v0_pip_torch" @("-m", "pip", "install", "--disable-pip-version-check", "torch", "--index-url", "https://download.pytorch.org/whl/cpu")
Step "v0_pip_libs"  @("-m", "pip", "install", "--disable-pip-version-check", "diffusers==0.34.0", "transformers>=4.46,<5", "sentencepiece", "einops", "protobuf", "safetensors", "pillow")
Step "v0_pip_video" @("-m", "pip", "install", "--disable-pip-version-check", "imageio", "imageio-ffmpeg")

Step "v1_fox_npu"  @($Gen, "--dit", "npu", "--name", "fox", "--prompt", "A red fox trotting through fresh snow at sunrise")
Step "v2_fox_cpu"  @($Gen, "--dit", "cpu", "--name", "fox", "--prompt", "A red fox trotting through fresh snow at sunrise")
Step "v3_toon_npu" @($Gen, "--dit", "npu", "--name", "toon", "--prompt", "A cheerful cartoon robot waving hello in a colorful workshop, 3D animation style")

"video job finished $(Get-Date -Format s)" | Out-File (Join-Path $Logs "video_job.log") -Encoding utf8
[KeepAwake2.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
