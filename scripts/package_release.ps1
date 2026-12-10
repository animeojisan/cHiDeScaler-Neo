param(
    [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$ExePath = '',
    [string]$Version = '0.99.7'
)

$ErrorActionPreference = 'Stop'
$SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path

# Never fall into PowerShell's interactive mandatory-parameter prompt.
# BUILD_RELEASE.bat passes ExePath explicitly, but retain safe automatic
# discovery so this script also works when launched directly.
if ([string]::IsNullOrWhiteSpace($ExePath)) {
    $exeCandidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:CARGO_TARGET_DIR)) {
        $exeCandidates.Add((Join-Path $env:CARGO_TARGET_DIR 'release\chidescaler-neo.exe'))
    }
    $exeCandidates.Add((Join-Path $SourceRoot 'cHiDeScaler-Neo.exe'))
    $exeCandidates.Add((Join-Path $SourceRoot 'target\release\chidescaler-neo.exe'))

    $resolvedExe = $exeCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if ($null -eq $resolvedExe) {
        throw 'Release executable was not found. Build chidescaler-neo first or pass -ExePath explicitly.'
    }
    $ExePath = $resolvedExe
}
$ExePath = (Resolve-Path -LiteralPath $ExePath).Path
$distRoot = Join-Path $SourceRoot 'dist'
$appRoot = Join-Path $distRoot 'cHiDeScaler-Neo'
$zipPath = Join-Path $distRoot ("cHiDeScaler-Neo-v{0}.zip" -f $Version)

if (Test-Path -LiteralPath $appRoot) { Remove-Item -LiteralPath $appRoot -Recurse -Force }
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
New-Item -ItemType Directory -Path $appRoot -Force | Out-Null

function Copy-RequiredFile([string]$RelativePath, [string]$DestinationDir = $appRoot) {
    $src = Join-Path $SourceRoot $RelativePath
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Required release file missing: $RelativePath"
    }
    New-Item -ItemType Directory -Path $DestinationDir -Force | Out-Null
    Copy-Item -LiteralPath $src -Destination $DestinationDir -Force
}

function Copy-OptionalFile([string]$RelativePath, [string]$DestinationDir) {
    $src = Join-Path $SourceRoot $RelativePath
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        New-Item -ItemType Directory -Path $DestinationDir -Force | Out-Null
        Copy-Item -LiteralPath $src -Destination $DestinationDir -Force
    }
}

Copy-Item -LiteralPath $ExePath -Destination (Join-Path $appRoot 'cHiDeScaler-Neo.exe') -Force
foreach ($f in @('LICENSE', 'README.md', 'THIRD_PARTY_NOTICES.md', 'presets.json')) {
    Copy-RequiredFile $f
}
foreach ($d in @('models', 'shaders', 'locales', 'slangp')) {
    $src = Join-Path $SourceRoot $d
    if (-not (Test-Path -LiteralPath $src -PathType Container)) {
        throw "Required release directory missing: $d"
    }
    Copy-Item -LiteralPath $src -Destination $appRoot -Recurse -Force
}

$backendRoot = Join-Path $appRoot 'backends'
New-Item -ItemType Directory -Path $backendRoot -Force | Out-Null
foreach ($f in @('DirectML.dll', 'onnxruntime.dll', 'onnxruntime_providers_shared.dll')) {
    Copy-RequiredFile (Join-Path 'backends' $f) $backendRoot
}

$dlssRoot = Join-Path $backendRoot 'dlssnr'
Copy-OptionalFile 'backends/dlssnr/backend.json' $dlssRoot
Copy-OptionalFile 'backends/dlssnr/neo_dlssnr_backend.dll' $dlssRoot
Copy-OptionalFile 'backends/dlssnr/README.md' $dlssRoot
Copy-OptionalFile 'backends/dlssnr/feature18_backend/LICENSE.resolve-dlss5.txt' (Join-Path $dlssRoot 'feature18_backend')
Copy-OptionalFile 'backends/dlssnr/runtime/README.txt' (Join-Path $dlssRoot 'runtime')

$neoRtxRoot = Join-Path $backendRoot 'neortx'
Copy-OptionalFile 'backends/neortx/配置方法.txt' $neoRtxRoot

$trtRoot = Join-Path $backendRoot 'tensorrt'
Copy-OptionalFile 'backends/tensorrt/README.md' $trtRoot
Copy-OptionalFile 'backends/tensorrt/backend.json.example' $trtRoot

# NeoAMD is distributed separately. Keep only the install instructions in Neo itself;
# the separately distributed Backend Pack intentionally contains no README.md, so users
# can copy the pack into this folder without an overwrite prompt.
$neoAmdRoot = Join-Path $backendRoot 'neoamd'
New-Item -ItemType Directory -Path $neoAmdRoot -Force | Out-Null
Copy-OptionalFile 'backends/neoamd/README.md' $neoAmdRoot

$badName = '(?i)(^settings\.json$|\.log$|\.dmp$|\.pdb$|\.ilk$|\.exp$|\.lib$|\.engine$|\.cache$|CONTINUE_IN_NEW_CHAT|TEST_GUIDE|CHANGES_ja|\.patch$|^validate_|BUILD_RELEASE\.log$)'
$bad = Get-ChildItem -LiteralPath $appRoot -Recurse -Force -File | Where-Object { $_.Name -match $badName }
if ($bad) {
    $bad | ForEach-Object { Write-Host "[LEAK] $($_.FullName)" }
    throw 'Public package contains development/private artifacts.'
}

$textExt = @('.md', '.txt', '.json', '.glsl')
$pathPatterns = @('C:\Users\', '/Users/', '/home/')
$pathHits = New-Object System.Collections.Generic.List[string]
Get-ChildItem -LiteralPath $appRoot -Recurse -File | Where-Object { $textExt -contains $_.Extension.ToLowerInvariant() } | ForEach-Object {
    $text = Get-Content -LiteralPath $_.FullName -Raw -ErrorAction SilentlyContinue
    if ($null -ne $text) {
        foreach ($pattern in $pathPatterns) {
            if ($text.Contains($pattern)) {
                $pathHits.Add($_.FullName)
                break
            }
        }
    }
}
if ($pathHits.Count -gt 0) {
    $pathHits | Sort-Object -Unique | ForEach-Object { Write-Host "[PATH] $_" }
    throw 'Public package text contains an absolute user/home path.'
}

# The public package must contain the current interpolation models only.
# The superseded RIFE 4.22 lite trio and NeoDRBA models must not be packaged.
$forbiddenModels = @(
    'models/RIFE/NeoRIFE_v1_2_fp16.onnx',
    'models/RIFE/NeoRIFE_v1_5_fp16.onnx',
    'models/RIFE/NeoRIFE_v1_5_Lite50_fp16.onnx',
    'models/RIFE/NeoRIFE_v1_5_Lite75_fp16.onnx',
    'models/RIFE/rife_v4.22_lite_fp16.onnx',
    'models/RIFE/rife_v4.22_Lite50_fp16.onnx',
    'models/RIFE/rife_v4.22_Lite75_fp16.onnx',
    'models/DRBA/NeoDRBA_fp16.onnx',
    'models/DRBA/NeoDRBA_Lite75_fp16.onnx'
)
foreach ($rel in $forbiddenModels) {
    if (Test-Path -LiteralPath (Join-Path $appRoot $rel)) {
        throw "Superseded model leaked into public package: $rel"
    }
}
$requiredModels = @(
    'models/RIFE/NeoRIFE_v1_6_fp16.onnx',
    'models/RIFE/NeoRIFE_v1_6_Lite50_fp16.onnx',
    'models/RIFE/NeoRIFE_v1_6_Lite75_fp16.onnx',
    'models/DRBA/distilDRBA_v2_lite_fp16.onnx'
)
foreach ($rel in $requiredModels) {
    if (-not (Test-Path -LiteralPath (Join-Path $appRoot $rel) -PathType Leaf)) {
        throw "Required current model missing: $rel"
    }
}

Compress-Archive -LiteralPath $appRoot -DestinationPath $zipPath -CompressionLevel Optimal -Force
Write-Host "[SUCCESS] $zipPath"
