param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$BuildDir
)
$ErrorActionPreference = 'Stop'
$rootPath = (Resolve-Path $Root).Path
$backendDir = Join-Path $rootPath 'backends\dlssnr'
$runtimeDir = Join-Path $backendDir 'runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null

$dll = Get-ChildItem -Path $BuildDir -Filter 'neo_dlssnr_backend.dll' -File -Recurse |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $dll) { throw "neo_dlssnr_backend.dll was not produced under $BuildDir" }

$installedDll = Join-Path $backendDir 'neo_dlssnr_backend.dll'
Copy-Item -Force $dll.FullName $installedDll
$shaAlgorithm = [Security.Cryptography.SHA256]::Create()
$dllStream = [IO.File]::OpenRead($installedDll)
try { $sha = [BitConverter]::ToString($shaAlgorithm.ComputeHash($dllStream)).Replace('-', '') }
finally { $dllStream.Dispose(); $shaAlgorithm.Dispose() }

$manifest = [ordered]@{
    backend_api = 1
    name = 'Neo DLSS Neural Rendering Feature 18 Backend'
    architecture = 'x86_64'
    bridge_abi = 1
    bridge = 'neo_dlssnr_backend.dll'
    runtime = 'runtime/nvngx_dlssnr.dll'
    required_files = @('neo_dlssnr_backend.dll')
    file_sha256 = [ordered]@{
        'neo_dlssnr_backend.dll' = $sha
    }
    runtime_candidates = @(
        'runtime/nvngx_dlssnr.dll',
        'runtime/community/nvngx_dlssnr.dll',
        'runtime/mod/nvngx_dlssnr.dll'
    )
    allow_user_runtime_replacement = $true
    replaceable_runtime_files = @(
        'runtime/nvngx_dlssnr.dll',
        'runtime/community/nvngx_dlssnr.dll',
        'runtime/mod/nvngx_dlssnr.dll'
    )
    compatibility_tags = @(
        'dlss-neural-rendering',
        'feature18',
        'zero-guidance',
        'same-resolution',
        'user-runtime',
        'eval-options-v2',
        'alignment-pad-v1',
        'advanced-model-controls'
    )
}
$manifestPath = Join-Path $backendDir 'backend.json'
$manifestJson = $manifest | ConvertTo-Json -Depth 6
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($manifestPath, $manifestJson + [Environment]::NewLine, $utf8NoBom)
Write-Host "Installed: $installedDll"
Write-Host "Bridge SHA-256: $sha"
