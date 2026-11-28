param(
    [string]$Name = "VoiceThingStudio",
    [ValidateSet("ru", "en")]
    [string]$Lang = "en",
    [string]$OutDir = "c:\Users\maria\Desktop\Voicething\dist",
    [switch]$SkipBuild,
    [switch]$SkipZip
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
foreach ($d in @("$env:LOCALAPPDATA\w64devkit\bin", "C:\w64devkit\bin")) {
    if (Test-Path $d) {
        $env:PATH = "$d;$env:PATH"
    }
}

if (-not $SkipBuild) {
    Write-Host "[1/5] Building release executable..." -ForegroundColor Yellow
    Set-Location $RepoRoot
    & cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed ($LASTEXITCODE)" }
}

$srcExe = Join-Path $RepoRoot "target\release\voicething-studio.exe"
if (-not (Test-Path $srcExe)) { throw "Missing $srcExe" }

$verLine = (& $srcExe --version 2>&1 | Out-String).Trim()
$ver = ($verLine -split '\s+')[-1]
if (-not $ver) { $ver = "4.0.0" }

$stageDir = Join-Path $OutDir $Name
$runtimeBackup = Join-Path $OutDir ".${Name}_runtime_backup"
Write-Host "[2/5] Preparing portable staging folder: $stageDir" -ForegroundColor Yellow
if (Test-Path (Join-Path $stageDir "runtime\onnxruntime.dll")) {
    if (Test-Path $runtimeBackup) { Remove-Item -Recurse -Force $runtimeBackup }
    Move-Item -Path (Join-Path $stageDir "runtime") -Destination $runtimeBackup -Force
}
if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "runtime") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "models\core") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "models\rvc") | Out-Null

$dstExe = Join-Path $stageDir "$Name.exe"
Copy-Item $srcExe $dstExe -Force
$srcIco = Join-Path $RepoRoot "assets\vc_128.ico"
if (Test-Path $srcIco) {
    Copy-Item $srcIco (Join-Path $stageDir "$Name.ico") -Force
}

Write-Host "[3/5] Collecting CUDA + ONNX Runtime DLLs..." -ForegroundColor Yellow
$vcInternal = "c:\Users\maria\Desktop\Voicething\vcclient_win_cuda_2.1.4-alpha\dist\main\_internal"
$rtSrcDirs = @(
    $runtimeBackup,
    "$vcInternal\onnxruntime\capi",
    "$vcInternal\torch\lib",
    $vcInternal,
    "c:\Users\maria\Desktop\Voicething\VoiceChangerF\runtime"
)
$dllPatterns = @(
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "onnxruntime_providers_cuda.dll",
    "cudart64_*.dll",
    "cublas64_*.dll",
    "cublasLt64_*.dll",
    "cufft64_*.dll",
    "cudnn*64_9.dll",
    "nvrtc64_*.dll",
    "nvrtc-builtins64_*.dll",
    "zlibwapi.dll"
)
$copiedDlls = 0
foreach ($pat in $dllPatterns) {
    $matched = @()
    foreach ($d in $rtSrcDirs) {
        if (Test-Path $d) {
            $found = Get-ChildItem -Path $d -Filter $pat -File -ErrorAction SilentlyContinue
            if ($found) {
                $matched = $found
                break
            }
        }
    }
    foreach ($f in $matched) {
        Copy-Item $f.FullName (Join-Path $stageDir "runtime\$($f.Name)") -Force
        $copiedDlls++
    }
}
if (-not (Test-Path (Join-Path $stageDir "runtime\onnxruntime.dll"))) {
    throw "Critical runtime DLL onnxruntime.dll missing in $stageDir\runtime! Backup preserved at $runtimeBackup"
}
if (Test-Path $runtimeBackup) { Remove-Item -Recurse -Force $runtimeBackup }
Write-Host "Copied $copiedDlls runtime DLLs into runtime\" -ForegroundColor Green

Write-Host "[4/5] Copying Core v4 & RVC models..." -ForegroundColor Yellow
Copy-Item (Join-Path $RepoRoot "models\core\*.onnx") (Join-Path $stageDir "models\core\") -Force
Copy-Item (Join-Path $RepoRoot "models\rvc\*") (Join-Path $stageDir "models\rvc\") -Recurse -Force

$launchBat = @"
@echo off
cd /d "%~dp0"
start "" "%~dp0$Name.exe"
"@
Set-Content -Path (Join-Path $stageDir "Launch.bat") -Value $launchBat -Encoding ASCII

if ($Lang -eq "en") {
    $readme = @"
VoiceThing Studio v$ver (Portable CUDA Edition)
==============================================
1. Launch $Name.exe (or Launch.bat).
2. In 'Device & Quality Config', select your Microphone as 'input', VB-Audio 'CABLE Input' as 'output', and your Headphones as 'monitor'.
3. Use the MODE slider ('Speed' <-> 'Quality'), adjust TUNE (e.g. +12 st), and click 'start'.
4. How to add your own RVC v2 .pth or .onnx voice model (no Python required!):
   - Click 'edit' at the top-right of the model bar.
   - Click 'Import .pth / .onnx...' and select any F0-enabled RVC v2 .pth (or .onnx) file.
   - .pth checkpoints (32k / 40k / 48k) are converted natively in under 1 second and auto-detect sample rate.
5. Requires an NVIDIA RTX/GTX GPU (CUDA) with a recent NVIDIA driver. Automatically falls back to CPU if unavailable.
"@
} else {
    $readme = @"
$Name v$ver (Портативная CUDA-сборка)
========================================
1. Запусти $Name.exe (или Launch.bat).
2. В 'input' выбери микрофон, в 'output' — 'CABLE Input (VB-Audio Virtual Cable)', в 'monitor' — наушники.
3. Нажми 'start' или проверь голос локально через 'Rec 4s' -> 'Loop' -> 'A: Dry / B: Voice'.
4. Требуется видеокарта NVIDIA (CUDA) с актуальным драйвером; при отсутствии сработает CPU-fallback.
"@
}
Set-Content -Path (Join-Path $stageDir "README.txt") -Value $readme -Encoding UTF8

Write-Host "[5/5] Self-verifying staged executable..." -ForegroundColor Yellow
$chkVer = (& $dstExe --version 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $chkVer) { throw "Staged exe --version check failed" }
Write-Host "Staged exe verified: $chkVer" -ForegroundColor Green

if (-not $SkipZip) {
    $zipPath = Join-Path $OutDir "$Name-v$ver-win64.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Write-Host "Packaging archive: $zipPath ..." -ForegroundColor Yellow
    Compress-Archive -Path "$stageDir\*" -DestinationPath $zipPath -CompressionLevel Fastest
    $zipInfo = Get-Item $zipPath
    $hash = (Get-FileHash $zipPath -Algorithm SHA256).Hash
    Write-Host ("Archive ready: {0} ({1:N1} MB) SHA256={2}" -f $zipInfo.FullName, ($zipInfo.Length / 1MB), $hash) -ForegroundColor Green
} else {
    Write-Host "Portable folder ready (SkipZip): $stageDir" -ForegroundColor Green
}
