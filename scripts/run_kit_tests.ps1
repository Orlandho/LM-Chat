# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
<#
.SYNOPSIS
    Runs the LM-Chat Kit tests in a real, windowless Kit process on Windows.

.DESCRIPTION
    Same launch as the tests-*.bat files of the Kit SDK: omni.kit.test starts one
    child Kit process for the startup check and one for the python tests in
    orlandodorival.lm_chat.kit.tests (configured by the [[test]] entries of
    exts/orlandodorival.lm_chat/config/extension.toml). run_kit_tests.sh does the same on
    Linux: keep both launches equal.

    Extensions missing from the SDK (for example omni.kit.ui_test) are pulled from the
    extension registry into a cache under the portable root, so the run does not touch,
    or prune, the global Kit extension cache.

    The exit code is Kit's, 0 when every test process passed. It is 3 when Kit found no
    failure but fewer tests ran than kit/tests has (with -TestFilter, when none ran).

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

# One line for each test: a method of a test class. tests/test_run_kit_tests.py checks this rule.
# Before the run, while a file that cannot be read still stops the script.
$testsDir = Join-Path $repoRoot "exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests"
$testLines = @(Get-ChildItem -LiteralPath $testsDir -Filter "test*.py" | Get-Content |
        Where-Object { $_ -cmatch '^    (async )?def test_' })
$expected = $testLines.Count
if ($expected -eq 0) {
    throw "No tests in $testsDir."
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

# Kit adds its summary to this file, which keeps the older runs.
$resultsFile = "$outputDir/ext_test_results.txt"
$olderLines = 0
if (Test-Path -LiteralPath $resultsFile) {
    $olderLines = @(Get-Content -LiteralPath $resultsFile).Count
}

Write-Host "Kit:           $KitExe"
Write-Host "Portable root: $PortableRoot"
Write-Host "Log:           $LogFile"
# Kit writes to stderr; in Windows PowerShell 5.1, "Stop" would abort on that output.
$ErrorActionPreference = "Continue"
$global:LASTEXITCODE = 1 # stays so when Kit cannot start
& $KitExe @kitArgs 2>&1 | Tee-Object -FilePath $LogFile -OutVariable kitOutput
$exitCode = $LASTEXITCODE

# The summary has a line for each test process, "[   ok   ] [ 18.6s] orlandodorival.lm_chat (Count: 97)".
# Kit 107 also prints it, and Kit 110 has it only in the file: a line in both counts once. A line with a bar
# comes from a test process itself.
$summary = @($kitOutput)
if (Test-Path -LiteralPath $resultsFile) {
    $summary += @(Get-Content -LiteralPath $resultsFile | Select-Object -Skip $olderLines)
}
$counts = @{}
foreach ($line in $summary) {
    $text = "$line" -replace "$([char] 27)\[[0-9;]*m", ""
    if ($text -match '^[^|]*orlandodorival\.lm_chat(-[^ ]+)? \(Count: ([0-9]+)\)') {
        $counts["name$($Matches[1])"] = [int] $Matches[2]
    }
}
$ran = 0
foreach ($count in $counts.Values) {
    $ran += $count
}

Write-Host "Kit exit code: $exitCode (per-process logs in $outputDir)"
Write-Host "Tests: $ran ran, $expected in the source"
if ($exitCode -ne 0) {
    Write-Host "Failed: Kit reported a failure or crashed."
    exit $exitCode
}
$needed = if ($TestFilter) { 1 } else { $expected }
if ($ran -lt $needed) {
    Write-Host "Failed: Kit found no failure, but tests are missing."
    exit 3
}
Write-Host "Passed."
exit 0
