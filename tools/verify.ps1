param(
    [string]$ScreenshotOut = "$PSScriptRoot\..\verify_gui.png"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$w64 = "$env:LOCALAPPDATA\w64devkit\bin"
if (Test-Path $w64) {
    $env:PATH = "$w64;$env:PATH"
}

Write-Host "`n=== [1/5] VoiceThing Studio v4.1 CheckSuite ===" -ForegroundColor Cyan
Set-Location $RepoRoot

Write-Host "[1/5] Running cargo test..." -ForegroundColor Yellow
& cargo test
if ($LASTEXITCODE -ne 0) { throw "cargo test failed with exit $LASTEXITCODE" }

Write-Host "`n[2/5] Running cargo build --release..." -ForegroundColor Yellow
& cargo build --release
if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed with exit $LASTEXITCODE" }

$exe = Join-Path $RepoRoot "target\release\voicething-studio.exe"
$exeInfo = Get-Item $exe
Write-Host ("Built: {0} ({1:N0} bytes)" -f $exeInfo.FullName, $exeInfo.Length) -ForegroundColor Green

Write-Host "`n[3/5] Running Cold Benchmark..." -ForegroundColor Yellow
$ErrorActionPreference = "Continue"
$benchCold = (& $exe --benchmark 2>&1 | Out-String)
$benchColdExit = $LASTEXITCODE
$ErrorActionPreference = "Stop"
Write-Host $benchCold
if ($benchColdExit -ne 0) { throw "Cold benchmark failed (exit $benchColdExit)" }

Write-Host "`n[4/5] Running Warm Benchmark..." -ForegroundColor Yellow
$ErrorActionPreference = "Continue"
$benchWarm = (& $exe --benchmark 2>&1 | Out-String)
$benchWarmExit = $LASTEXITCODE
$ErrorActionPreference = "Stop"
Write-Host $benchWarm
if ($benchWarmExit -ne 0) { throw "Warm benchmark failed (exit $benchWarmExit)" }

Write-Host "`n[5/5] Running DPI-aware GUI Smoke Test..." -ForegroundColor Yellow
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public class VerifyWinCap {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder text, int count);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdcBlt, uint nFlags);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
    public static IntPtr FindMainWindow(int pid) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((hWnd, lParam) => {
            uint p; GetWindowThreadProcessId(hWnd, out p);
            if (p == (uint)pid && IsWindowVisible(hWnd)) {
                var sb = new StringBuilder(256);
                GetWindowText(hWnd, sb, 256);
                if (sb.ToString().Contains("VoiceThing")) { found = hWnd; return false; }
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@

[VerifyWinCap]::SetProcessDPIAware() | Out-Null
$p = Start-Process -FilePath $exe -PassThru
$hwnd = [IntPtr]::Zero
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 250
    $p.Refresh()
    if ($p.HasExited) { throw "GUI exited prematurely with code $($p.ExitCode)" }
    $cand = [VerifyWinCap]::FindMainWindow($p.Id)
    if ($cand -ne [IntPtr]::Zero) {
        $r = New-Object VerifyWinCap+RECT
        [VerifyWinCap]::GetWindowRect($cand, [ref]$r) | Out-Null
        if (($r.Right - $r.Left) -gt 400) {
            $hwnd = $cand
            break
        }
    }
}
if ($hwnd -eq [IntPtr]::Zero) {
    if (-not $p.HasExited) { $p.Kill() }
    throw "Timed out waiting for VoiceThing Studio window"
}

Start-Sleep -Milliseconds 1500
$p.Refresh()
$rect = New-Object VerifyWinCap+RECT
[VerifyWinCap]::GetWindowRect($hwnd, [ref]$rect) | Out-Null
$w = [Math]::Max(1, $rect.Right - $rect.Left)
$h = [Math]::Max(1, $rect.Bottom - $rect.Top)
$wsMB = [math]::Round($p.WorkingSet64 / 1MB, 1)
$privMB = [math]::Round($p.PrivateMemorySize64 / 1MB, 1)

$bmp = New-Object System.Drawing.Bitmap($w, $h)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
[VerifyWinCap]::PrintWindow($hwnd, $hdc, 2) | Out-Null
$g.ReleaseHdc($hdc)
$g.Dispose()
New-Item -ItemType Directory -Force -Path (Split-Path $ScreenshotOut) | Out-Null
$bmp.Save($ScreenshotOut, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()

$sw = [System.Diagnostics.Stopwatch]::StartNew()
[VerifyWinCap]::PostMessage($hwnd, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null
$p.WaitForExit(5000) | Out-Null
$sw.Stop()
if (-not $p.HasExited) {
    $p.Kill()
    $p.WaitForExit()
    throw "GUI failed to close cleanly within 5s"
}

Write-Host "GUI_OK HWND=$hwnd Size=${w}x${h} WorkingSet=${wsMB}MB Private=${privMB}MB CloseMs=$($sw.ElapsedMilliseconds) ExitCode=$($p.ExitCode)" -ForegroundColor Green
Write-Host "Screenshot saved: $ScreenshotOut" -ForegroundColor Cyan
Write-Host "`n=== ALL CHECKS PASSED ===" -ForegroundColor Green
