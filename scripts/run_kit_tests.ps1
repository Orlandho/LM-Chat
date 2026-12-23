# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
<#
.SYNOPSIS
    Runs the LM-Chat Kit tests in a real, windowless Kit process.

.DESCRIPTION
    Same launch as the tests-*.bat files of the Kit SDK: omni.kit.test starts one
    child Kit process for the startup check and one for the python tests in
    orlandodorival.lm_chat.kit.tests (configured by the [[test]] entries of
    exts/orlandodorival.lm_chat/config/extension.toml).

    Extensions missing from the SDK (for example omni.kit.ui_test) are pulled from the
    extension registry into a cache under the portable root, so the run does not touch,
    or prune, the global Kit extension cache.

    The exit code is Kit's: 0 when every test process passed.

.PARAMETER KitExe
    Path to kit.exe. Defaults to the KIT_EXE environment variable.

.PARAMETER PortableRoot
    Kit portable root (data, logs, registry cache). Reused between runs, so downloads
    happen once. Defaults to a folder in the temp directory.

.PARAMETER LogFile
    Where to save the full console log. Defaults to kit-tests.log in the portable root.

.PARAMETER TestFilter
    Optional omni.kit.test filter: only tests whose name contains it run, for example
    "test_smoke" or "TestKitSceneGateway".

.EXAMPLE
    ./scripts/run_kit_tests.ps1 -KitExe C:\kit-sdk\kit.exe
#>
[CmdletBinding()]
param(
    [string] $KitExe = $env:KIT_EXE,
    [string] $PortableRoot = (Join-Path ([IO.Path]::GetTempPath()) "lm_chat_kit_tests"),
    [string] $LogFile = "",
    [string] $TestFilter = ""
)

$ErrorActionPreference = "Stop"

if (-not $KitExe -or -not (Test-Path -LiteralPath $KitExe -PathType Leaf)) {
    throw "kit.exe not found. Pass -KitExe or set KIT_EXE (current value: '$KitExe')."
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$kitDir = Split-Path -Parent (Resolve-Path -LiteralPath $KitExe)
# The run writes and caches extensions under the portable root. Refuse Kit's own data
# folder, so a run can never write to, or prune, the extension cache of other apps.
if ($env:LOCALAPPDATA) {
    $kitDataDir = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA "ov")).TrimEnd("\")
    $rootFull = [IO.Path]::GetFullPath($PortableRoot).TrimEnd("\")
    if ($rootFull -ieq $kitDataDir -or $rootFull.StartsWith("$kitDataDir\", [StringComparison]::OrdinalIgnoreCase)) {
        throw "PortableRoot must not be inside $kitDataDir (Kit's shared data and extension cache)."
    }
}
New-Item -ItemType Directory -Force -Path $PortableRoot | Out-Null
$PortableRoot = (Resolve-Path -LiteralPath $PortableRoot).Path -replace "\\", "/"
$outputDir = "$PortableRoot/testoutput"
$cacheDir = "$PortableRoot/registry-cache"
if (-not $LogFile) {
    $LogFile = Join-Path $PortableRoot "kit-tests.log"
}

# Extension folders of the SDK (kit-sdk layout) or of a kit-app-template build
# (kit.exe in <build>/kit, extensions next to it in <build>).
$extFolders = @((Join-Path $repoRoot "exts") -replace "\\", "/")
foreach ($base in @($kitDir, (Split-Path -Parent $kitDir))) {
    foreach ($name in @("exts", "extscache", "apps")) {
        $folder = Join-Path $base $name
        if (Test-Path -LiteralPath $folder -PathType Container) {
            $extFolders += $folder -replace "\\", "/"
        }
    }
}

# The registry settings must reach the child test processes too (testExtArgs).
$registrySettings = @(
    "--/exts/omni.kit.registry.nucleus/cachePath=$cacheDir",
    "--/exts/omni.kit.registry.nucleus/cachePrune/enabled=false"
)

$kitArgs = @(
    "--no-window",
    "--enable", "omni.kit.test",
    "--enable", "omni.kit.loop-default",
    "--/app/enableStdoutOutput=0",
    "--/exts/omni.kit.test/testExts/0='orlandodorival.lm_chat'",
    "--/exts/omni.kit.test/testExtOutputPath=$outputDir",
    "--portable-root", $PortableRoot,
    "--/telemetry/mode=test"
) + $registrySettings
for ($i = 0; $i -lt $registrySettings.Count; $i++) {
    $kitArgs += "--/exts/omni.kit.test/testExtArgs/$i=$($registrySettings[$i])"
}
if ($TestFilter) {
    $kitArgs += "--/exts/omni.kit.test/runTestsFilter=$TestFilter"
}
foreach ($folder in $extFolders) {
    $kitArgs += @("--ext-folder", $folder)
}

Write-Host "Kit:           $KitExe"
Write-Host "Portable root: $PortableRoot"
Write-Host "Log:           $LogFile"
# Kit writes to stderr; in Windows PowerShell 5.1, "Stop" would abort on that output.
$ErrorActionPreference = "Continue"
& $KitExe @kitArgs 2>&1 | Tee-Object -FilePath $LogFile
$exitCode = $LASTEXITCODE
Write-Host "Kit exit code: $exitCode (per-process logs in $outputDir)"
exit $exitCode
