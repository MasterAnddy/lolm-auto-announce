[CmdletBinding()]
param(
    [string]$OutputPath = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$projectRoot = Split-Path -Parent $PSScriptRoot
$projectName = Split-Path -Leaf $projectRoot
$projectParent = Split-Path -Parent $projectRoot
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
if (-not $OutputPath) {
    $OutputPath = Join-Path $projectParent "WildRift-Summoner-Tracker-Source-Handoff-$stamp.zip"
}
$OutputPath = [System.IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath $OutputPath) {
    throw "Output already exists; refusing to overwrite: $OutputPath"
}

$tempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
$stagingRoot = Join-Path $tempRoot ("wildrift-source-handoff-" + [guid]::NewGuid().ToString("N"))
$stagingRoot = [System.IO.Path]::GetFullPath($stagingRoot)
if (-not $stagingRoot.StartsWith($tempRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Staging path is outside the system temporary directory: $stagingRoot"
}
$bundleRoot = Join-Path $stagingRoot $projectName

$rootFiles = @(".gitignore")
$rootPatterns = @("*.py", "*.bat", "*.md", "*.ps1", "requirements*.txt", "*.example.json")
foreach ($pattern in $rootPatterns) {
    $rootFiles += Get-ChildItem -LiteralPath $projectRoot -File -Filter $pattern |
        ForEach-Object { $_.Name }
}
$rootFiles = $rootFiles | Sort-Object -Unique

$requiredAsciiFiles = @(
    ".gitignore", "README.md", "DEVELOPMENT.md", "requirements.txt",
    "requirements-video.txt", "app.py", "discord_stream.py",
    "stage_classifier.py", "app_config.example.json",
    "local_ai_config.example.json"
)

$allowedTrees = @("assets", "docs", "local_ui", "scripts", "tests")
$modelFiles = @(
    "models\stage_classifier\mobilenetv2-12.onnx",
    "models\stage_classifier\labels.json",
    "models\stage_classifier\current\stage_head.npz",
    "models\stage_classifier\current\stage_meta.json",
    "models\stage_classifier\current\evaluation.json"
)
$dataFiles = @(
    "data\hero_data.json",
    "data\discord_channels.example.json",
    "data\discord_voice_config.example.json"
)

function Copy-RelativeFile {
    param([Parameter(Mandatory = $true)][string]$RelativePath)
    $source = Join-Path $projectRoot $RelativePath
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Required handoff file is missing: $RelativePath"
    }
    $destination = Join-Path $bundleRoot $RelativePath
    $destinationParent = Split-Path -Parent $destination
    $null = New-Item -ItemType Directory -Path $destinationParent -Force
    Copy-Item -LiteralPath $source -Destination $destination
}

try {
    $null = New-Item -ItemType Directory -Path $bundleRoot -Force
    foreach ($relativePath in $requiredAsciiFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $relativePath) -PathType Leaf)) {
            throw "Required project file is missing: $relativePath"
        }
    }
    foreach ($relativePath in $rootFiles) {
        Copy-RelativeFile -RelativePath $relativePath
    }
    foreach ($tree in $allowedTrees) {
        $sourceRoot = Join-Path $projectRoot $tree
        Get-ChildItem -LiteralPath $sourceRoot -File -Recurse | Where-Object {
            $_.Extension -notin @(".pyc", ".pyo") -and
            $_.FullName -notmatch "[\\/]__pycache__[\\/]"
        } | ForEach-Object {
            $relativePath = $_.FullName.Substring($projectRoot.Length + 1)
            Copy-RelativeFile -RelativePath $relativePath
        }
    }
    foreach ($relativePath in ($modelFiles + $dataFiles)) {
        Copy-RelativeFile -RelativePath $relativePath
    }

    $manifestPath = Join-Path $bundleRoot "MANIFEST.sha256"
    $manifestLines = Get-ChildItem -LiteralPath $bundleRoot -File -Recurse | Where-Object {
        $_.FullName -ne $manifestPath
    } | Sort-Object FullName | ForEach-Object {
        $relativePath = $_.FullName.Substring($bundleRoot.Length + 1).Replace("\", "/")
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $relativePath"
    }
    [System.IO.File]::WriteAllLines($manifestPath, $manifestLines, [System.Text.UTF8Encoding]::new($false))

    $outputParent = Split-Path -Parent $OutputPath
    $null = New-Item -ItemType Directory -Path $outputParent -Force
    Compress-Archive -LiteralPath $bundleRoot -DestinationPath $OutputPath -CompressionLevel Optimal
    Write-Output $OutputPath
}
finally {
    if (Test-Path -LiteralPath $stagingRoot) {
        $resolvedStage = [System.IO.Path]::GetFullPath($stagingRoot)
        if ($resolvedStage.StartsWith($tempRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force
        }
    }
}
