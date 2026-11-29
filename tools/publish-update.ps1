param(
    [string]$Repo = "veloclip-updatelol/voicething",
    [string]$Notes = "VoiceThing Studio cloud update release",
    [switch]$CompressGz
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path "$PSScriptRoot\..").Path
$script = (Resolve-Path "$PSScriptRoot\..\..\..\velo-update-engine\scripts\publish-release.ps1").Path
if (-not (Test-Path $script)) {
    Write-Error "Shared publish script not found at $script"
    exit 1
}

& $script -App voicething -Repo $Repo -Notes $Notes -ProjectDir $ProjectDir -CompressGz:$CompressGz
exit $LASTEXITCODE
