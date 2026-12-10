# SPDX-License-Identifier: GPL-3.0-only
#
# Copy the Visual C++ runtime DLLs the Windows build imports into the folder
# given, beside the binary, and print each file's name.
#
# ONNX Runtime's prebuilt library is built against the DLL runtime, so the
# backend imports these four DLLs and cannot link them in. Shipped beside the
# binary, they are found there first, so the backend needs no Visual C++
# Redistributable installed. They come from this machine's newest Visual
# Studio, from the redist folder the build tools use (%VCToolsRedistDir%):
# Microsoft's redistribution terms let these files ship unmodified with a
# program. See https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution#visual-c-runtime-files
#
# Used by `just stage` and by the release workflow, so a local stage and a
# published archive carry the same files.
param(
    [Parameter(Mandatory = $true)]
    [string] $Destination
)
$ErrorActionPreference = "Stop"

$dlls = "msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe is not at $vswhere. Install the Visual Studio Build Tools with the C++ workload."
}
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) {
    throw "No Visual Studio with the C++ build tools is installed."
}
# The redist version the build tools default to, which %VCToolsRedistDir% names.
$version = (Get-Content (Join-Path $vs "VC\Auxiliary\Build\Microsoft.VCRedistVersion.default.txt")).Trim()
$crt = Get-ChildItem (Join-Path $vs "VC\Redist\MSVC\$version\x64") -Directory -Filter "Microsoft.VC14*.CRT" |
    Select-Object -First 1
if (-not $crt) {
    throw "No Microsoft.VC14*.CRT folder under $vs\VC\Redist\MSVC\$version\x64."
}

New-Item -ItemType Directory -Force $Destination | Out-Null
foreach ($dll in $dlls) {
    Copy-Item (Join-Path $crt.FullName $dll) $Destination -Force
    Write-Output $dll
}
