# Builds build\sweep.exe and build\sched.exe with nvcc using the Visual Studio 2022 environment.
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio with the C++ tools was not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "build") | Out-Null
$flags = "-O3 -std=c++17 -arch=sm_86 -diag-suppress 20014"
$cmd = "`"$vcvars`" >nul 2>&1 && cd /d `"$PSScriptRoot`" && " +
       "nvcc $flags src/main.cu src/kernels.cu -o build/sweep.exe && " +
       "nvcc $flags src/sched.cu -o build/sched.exe"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Output "built build\sweep.exe and build\sched.exe"
