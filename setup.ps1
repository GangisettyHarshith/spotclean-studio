<#
.SYNOPSIS
    SpotClean Studio - One-shot Windows Setup Script.
    Creates a local Python virtual environment, installs dependencies,
    checks FFmpeg, and registers the global `run-watermark` command.

.EXAMPLES
    .\setup.ps1             # Full setup + install global `run-watermark` command
    .\setup.ps1 -NoAlias    # Only set up .venv and dependencies (don't touch PATH)
    .\setup.ps1 -Force      # Overwrite an existing `run-watermark` shim
#>
param(
    [switch]$NoAlias,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$AppDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir  = Split-Path -Parent $AppDir
$VenvDir  = Join-Path $AppDir ".venv"
$VenvPy   = Join-Path $VenvDir "Scripts\python.exe"
$ParentPy = Join-Path $RootDir ".venv\Scripts\python.exe"
$Launcher = Join-Path $AppDir "Start_Logo_Remover.bat"
$PsLaunch = Join-Path $RootDir "watermark.ps1"
$BinDir   = Join-Path $env:USERPROFILE ".local\bin"
$ShimCmd  = Join-Path $BinDir "run-watermark.cmd"

function Step([string]$m) { Write-Host "[Setup] $m" -ForegroundColor Cyan }
function Ok([string]$m)   { Write-Host "[OK]    $m" -ForegroundColor Green }
function Warn([string]$m) { Write-Host "[Warn]  $m" -ForegroundColor Yellow }

Write-Host ""
Write-Host "=====================================================" -ForegroundColor DarkGray
Write-Host "  SpotClean Studio - Windows One-Shot Setup" -ForegroundColor White
Write-Host "=====================================================" -ForegroundColor DarkGray

# 1. Check required files
foreach ($f in @("engine.py", "server.py", "recursive_clean_cli.py", "static\index.html", "templates\star_photo_62.npy", "templates\star_video_56.npy")) {
    $fp = Join-Path $AppDir $f
    if (-not (Test-Path $fp)) {
        throw "Missing required file: $fp"
    }
}
Ok "App files verified."

# 2. Pick existing venv or create a fresh .venv inside watermark_remover_app\
$PyExe = $null
if (Test-Path $VenvPy) {
    $PyExe = $VenvPy
    Ok "Using existing venv: $VenvDir"
} elseif (Test-Path $ParentPy) {
    $PyExe = $ParentPy
    Ok "Using workspace venv: $(Split-Path -Parent (Split-Path -Parent $ParentPy))"
} else {
    $bootExe = $null
    $bootArgs = @()
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $bootExe = (Get-Command python).Source
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $bootExe = (Get-Command py).Source
        $bootArgs = @("-3")
    } else {
        throw "Python 3 not found. Install from https://www.python.org/downloads/ (check 'Add Python to PATH') or run: winget install Python.Python.3.11"
    }
    Step "Creating virtual environment at $VenvDir ..."
    & $bootExe @bootArgs -m venv $VenvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
        throw "Failed to create Python virtual environment."
    }
    $PyExe = $VenvPy
    Ok "Created virtual environment."
}

# 3. Install required Python packages only if missing
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $PyExe -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(m) for m in ('cv2','numpy','PIL')) else 1)"
$depsOk = ($LASTEXITCODE -eq 0)
if (-not $depsOk) {
    Step "Installing required packages (opencv-python, numpy, pillow)..."
    & $PyExe -m pip install --upgrade pip
    & $PyExe -m pip install -r (Join-Path $AppDir "requirements.txt")
    $pipExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($pipExit -ne 0) {
        throw "Package installation failed."
    }
    Ok "Python packages installed."
} else {
    $ErrorActionPreference = $prevEap
    Ok "Python packages already installed (opencv-python, numpy, pillow)."
}

# 4. Check FFmpeg (needed for video export; photos work without it)
$ffAppLocal = Join-Path $AppDir "tools\ffmpeg\ffmpeg.exe"
$ffLocal = Join-Path $RootDir "tools\ffmpeg\ffmpeg.exe"
$ffSys   = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (Test-Path $ffAppLocal) {
    Ok "FFmpeg found: $ffAppLocal"
} elseif (Test-Path $ffLocal) {
    Ok "FFmpeg found: $ffLocal"
} elseif ($ffSys) {
    Ok "FFmpeg found on PATH: $($ffSys.Source)"
} else {
    Warn "FFmpeg not found (photos work now; for videos run: winget install Gyan.FFmpeg)"
}

# 5. Register global `run-watermark` command in %USERPROFILE%\.local\bin (no admin needed!)
if (-not $NoAlias) {
    if (-not (Test-Path $BinDir)) {
        New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
    }

    if ((Test-Path $ShimCmd) -and (-not $Force)) {
        Ok "Global command already exists: $ShimCmd (use -Force to overwrite)"
    } else {
        if (Test-Path $PsLaunch) {
            $shimBody = "@echo off`r`npowershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$PsLaunch`" %*`r`n"
        } else {
            $shimBody = @"
@echo off
setlocal
if /i "%~1"=="-Stop" goto do_stop
if /i "%~1"=="--stop" goto do_stop
if /i "%~1"=="-Clean" goto do_clean
if /i "%~1"=="--clean" goto do_clean
if /i "%~1"=="-Port" goto do_port
if /i "%~1"=="--port" goto do_port
goto do_serve

:do_stop
powershell.exe -NoProfile -Command "`$pf = '$AppDir\.spotclean.pid'; if (Test-Path `$pf) { `$p = (Get-Content `$pf | Select-Object -First 1); if (`$p -match '^\d+$') { Stop-Process -Id ([int]`$p) -Force -ErrorAction SilentlyContinue; Write-Host '[SpotClean] Stopped server.' } Remove-Item `$pf,'$AppDir\.spotclean.port' -Force -ErrorAction SilentlyContinue } else { `$c = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue; if (`$c) { `$c | ForEach-Object { Stop-Process -Id `$_.OwningProcess -Force -ErrorAction SilentlyContinue }; Write-Host '[SpotClean] Stopped server on port 8765.' } else { Write-Host '[SpotClean] No running SpotClean server found.' } }"
exit /b %errorlevel%

:do_clean
"$PyExe" "$AppDir\recursive_clean_cli.py" "%~2" %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:do_port
if not "%~2"=="" set "LOGO_REMOVER_PORT=%~2"
goto do_serve

:do_serve
"$PyExe" "$AppDir\server.py"
exit /b %errorlevel%
"@
        }
        Set-Content -Path $ShimCmd -Value $shimBody -Encoding ascii
        Ok "Installed global command: $ShimCmd"
    }

    # Ensure %USERPROFILE%\.local\bin is in User PATH
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @()
    if ($userPath) { $parts = $userPath -split ";" | Where-Object { $_ -ne "" } }
    $hasBin = $parts | Where-Object { $_.TrimEnd("\").ToLower() -eq $BinDir.TrimEnd("\").ToLower() }
    if (-not $hasBin) {
        $newPath = (($parts + $BinDir) -join ";")
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        $env:Path = "$env:Path;$BinDir"
        Ok "Added $BinDir to User PATH (restart open terminals to pick it up)."
    } else {
        Ok "$BinDir is already in User PATH."
    }
}

Write-Host ""
Write-Host "Setup complete! Run from any terminal:" -ForegroundColor Green
Write-Host "  run-watermark                                   # Launch server + browser UI" -ForegroundColor White
Write-Host "  run-watermark -Clean `"C:\path\to\file_or_dir`"   # Headless batch cleanup" -ForegroundColor White
Write-Host "  run-watermark -Stop                             # Stop running server" -ForegroundColor White
Write-Host ""
