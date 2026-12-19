# SPDX-License-Identifier: GPL-3.0-only
#
# Write `build.json` beside the binary `just stage` put in the current
# directory, as the Unix recipe does: the target it was built for, and the
# accelerator the binary itself names. Fails without leaving one.
$ErrorActionPreference = "Stop"

$out = Join-Path (Get-Location).Path "build.json"
if (Test-Path $out) { Remove-Item $out -Force }

$accel = & .\super-voice-backend-kokoro.exe --built-for
if ($LASTEXITCODE -ne 0 -or -not $accel) {
    throw "the staged binary named no accelerator"
}
$target = & rustc --print host-tuple
if ($LASTEXITCODE -ne 0 -or -not $target) {
    throw "rustc named no host target"
}

# Not Set-Content: its UTF-8 starts with a byte order mark, which is not JSON.
try {
    [IO.File]::WriteAllText($out, "{ `"target`": `"$target`", `"accel`": `"$accel`" }`n")
} catch {
    Remove-Item $out -Force -ErrorAction SilentlyContinue
    throw
}
