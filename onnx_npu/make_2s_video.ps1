# 1) free disk space (only regenerable files)  2) render one 2-second Neodragon clip (49 frames)
#    with the CPU+NPU combo.  Logs: onnx_npu\logs\m*.log   Video: onnx_npu\videos\fox_npu.mp4
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Logs = Join-Path $PSScriptRoot "logs"
$Dit = Join-Path $PSScriptRoot "dit_onnx"
$Snap = Get-ChildItem (Join-Path $Root "models\hf_cache\models--Qualcomm-AI-Research--Neodragon\snapshots") -Directory | Select-Object -First 1
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Py = Join-Path $Root ".venv-qnn\Scripts\python.exe"

function FreeGB { "{0:N1} GB free on C:" -f ((Get-PSDrive C).Free / 1GB) }
$clean = Join-Path $Logs "m0_cleanup.log"
"=== cleanup $(Get-Date -Format s) | before: $(FreeGB) ===" | Out-File $clean -Encoding utf8
# stage-0 NPU contexts: not used by the CPU+NPU combo (stage 0 runs in the stage-1 bucket)
Get-ChildItem $Dit -Filter "block_??_s0_qnn_ctx*" | Remove-Item -Force -Verbose 4>&1 | Out-File $clean -Append -Encoding utf8
# fp16 duplicates of weights in the model snapshot (the pipeline loads the fp32 files)
if ($Snap) {
    Get-ChildItem $Snap.FullName -Recurse -Filter "*.fp16.safetensors" | Remove-Item -Force -Verbose 4>&1 | Out-File $clean -Append -Encoding utf8
}
# pip download cache (re-downloadable)
& $Py -m pip cache purge 2>&1 | Out-File $clean -Append -Encoding utf8
"=== after: $(FreeGB) ===" | Out-File $clean -Append -Encoding utf8
Write-Host (Get-Content $clean -Tail 1)

Add-Type -Namespace KeepAwake8 -Name Native -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[KeepAwake8.Native]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$log = Join-Path $Logs "m1_fox_2s.log"
"=== m1_fox_2s $(Get-Date -Format s) ===" | Out-File $log -Encoding utf8
& $Py (Join-Path $PSScriptRoot "gen_video.py") --dit npu --name fox --num_frames 49 `
    --prompt "A red fox trotting through fresh snow at sunrise" 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -Variable lines | Write-Host
$lines | Out-File $log -Append -Encoding utf8
"=== exit $LASTEXITCODE $(Get-Date -Format s) ===" | Out-File $log -Append -Encoding utf8
[KeepAwake8.Native]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
