param([Parameter(Mandatory=$true)][string]$Root)
$ErrorActionPreference = 'Stop'
$rootReal = (Resolve-Path -LiteralPath $Root).Path
$workspace = $null
$links = @()
$exitCode = 1
$transcriptStarted = $false
function Invoke-BuildCommand([string]$Executable, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    & $Executable @Arguments
    $nativeExit = $LASTEXITCODE
    if ($nativeExit -ne 0) { throw "Command failed (exit $nativeExit): $Executable" }
}
try {
    Start-Transcript -LiteralPath (Join-Path $rootReal 'BUILD_DLSSNR_BACKEND.log') -Force | Out-Null
    $transcriptStarted = $true
    Write-Host '============================================================'
    Write-Host 'cHiDeScaler-Neo v0.99.7 DLSSNR Feature 18 + Neo release build'
    Write-Host '============================================================'
    Write-Host "Root: $rootReal"
    $sdkReal = $env:DLSS_SDK_ROOT
    if (-not $sdkReal) {
        foreach ($relative in @('external\DLSS', 'external\DLSS-main')) {
            $candidate = Join-Path $rootReal $relative
            if (Test-Path -LiteralPath (Join-Path $candidate 'include\nvsdk_ngx.h')) { $sdkReal = $candidate; break }
        }
    }
    if (-not $sdkReal) { throw 'DLSS SDK missing. Place NVIDIA/DLSS under external/DLSS or external/DLSS-main, or set DLSS_SDK_ROOT.' }
    $sdkReal = (Resolve-Path -LiteralPath $sdkReal).Path
    if (-not (Test-Path -LiteralPath (Join-Path $sdkReal 'include\nvsdk_ngx.h'))) { throw "Invalid DLSS SDK: $sdkReal" }
    $ngxLib = $null
    foreach ($relative in @('lib\Windows_x86_64\x64\nvsdk_ngx_d.lib', 'lib\Windows_x86_64\x86_64\nvsdk_ngx_d.lib', 'lib\Windows_x86_64\x64\nvsdk_ngx_s.lib', 'lib\Windows_x86_64\x86_64\nvsdk_ngx_s.lib')) {
        $candidate = Join-Path $sdkReal $relative
        if (Test-Path -LiteralPath $candidate) { $ngxLib = $candidate; break }
    }
    if (-not $ngxLib) { throw "NGX import library missing below $sdkReal\lib" }
    $cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $cmakeExe = if ($cmake) { $cmake.Source } else { $null }
    if (-not $cmakeExe) {
        foreach ($edition in @('Community', 'Professional', 'Enterprise', 'BuildTools')) {
            foreach ($programRoot in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
                if (-not $programRoot) { continue }
                $candidate = Join-Path $programRoot "Microsoft Visual Studio\2022\$edition\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
                if (Test-Path -LiteralPath $candidate) { $cmakeExe = $candidate; break }
            }
            if ($cmakeExe) { break }
        }
    }
    if (-not $cmakeExe) { throw 'CMake missing. Install the Visual Studio C++ workload and CMake tools.' }
    Write-Host "DLSS SDK: $sdkReal"
    Write-Host "NGX import lib: $ngxLib"
    Write-Host "CMake: $cmakeExe"
    # Unique NTFS junctions supply ASCII paths without any drive letters.
    # Existing SUBST mappings belong to the user and are left untouched.
    $baseCandidates = @()
    if ($env:PUBLIC) { $baseCandidates += (Join-Path $env:PUBLIC 'Documents\NeoBuild') }
    if ($env:SystemDrive) { $baseCandidates += ($env:SystemDrive + '\NeoBuild') }
    foreach ($baseDir in $baseCandidates) {
        if ($baseDir -match '[^\x00-\x7f]') { continue }
        try {
            $candidate = Join-Path $baseDir ('dlssnr-' + [Guid]::NewGuid().ToString('N'))
            New-Item -ItemType Directory -Path $candidate -Force -ErrorAction Stop | Out-Null
            $workspace = [IO.Path]::GetFullPath($candidate)
            break
        } catch { Write-Host "[INFO] Cannot use temporary directory: $baseDir" }
    }
    if (-not $workspace) { throw 'Could not create an ASCII temporary directory under Public/Documents/NeoBuild or SystemDrive/NeoBuild.' }
    $rootSafe = Join-Path $workspace 'source'
    $sdkSafe = Join-Path $workspace 'sdk'
    New-Item -ItemType Junction -Path $rootSafe -Target $rootReal | Out-Null
    $links += $rootSafe
    New-Item -ItemType Junction -Path $sdkSafe -Target $sdkReal | Out-Null
    $links += $sdkSafe
    $buildDir = Join-Path $workspace 'build'
    Write-Host "[INFO] ASCII-safe Neo path: $rootSafe"
    Write-Host "[INFO] ASCII-safe SDK path: $sdkSafe"
    Write-Host '[1/4] Configuring DLSSNR Feature 18 bridge...'
    Invoke-BuildCommand $cmakeExe @('-S', (Join-Path $rootSafe 'backends\dlssnr\feature18_backend'), '-B', $buildDir, '-A', 'x64', "-DDLSS_SDK_ROOT=$sdkSafe")
    Write-Host '[2/4] Building DLSSNR Feature 18 bridge...'
    Invoke-BuildCommand $cmakeExe @('--build', $buildDir, '--config', 'Release')
    Write-Host '[3/4] Installing bridge and writing verified manifest...'
    & (Join-Path $rootSafe 'scripts\install_dlssnr_backend.ps1') -Root $rootSafe -BuildDir $buildDir
    if ($env:NEO_DLSSNR_BACKEND_ONLY) {
        Write-Host '[INFO] NEO_DLSSNR_BACKEND_ONLY is set; skipping the Neo executable build.'
    } else {
        Write-Host '[4/4] Building Neo release executable...'
        Push-Location -LiteralPath $rootSafe
        try {
            Invoke-BuildCommand $env:ComSpec @('/d', '/c', 'BUILD_RELEASE.bat', '/nopause')
        } finally { Pop-Location }
    }
    $exitCode = 0
    Write-Host '[PASS] Build flow completed successfully.'
} catch {
    Write-Host ('[ERROR] ' + $_.Exception.Message) -ForegroundColor Red
} finally {
    # Delete only this invocation's junctions, never their target directories.
    foreach ($link in $links) {
        try {
            $item = Get-Item -LiteralPath $link -Force -ErrorAction Stop
            if ($item.LinkType -ne 'Junction' -or [IO.Path]::GetDirectoryName($item.FullName) -ne $workspace) { throw "Unexpected temporary link: $link" }
            [IO.Directory]::Delete($link)
        } catch { Write-Host ('[WARN] Temporary link cleanup failed: ' + $_.Exception.Message) }
    }
    # Retain build files and CMake logs for diagnostics; no source links remain.
    if ($workspace) { Write-Host "[INFO] Build files retained at: $workspace\build" }
    if ($transcriptStarted) { Stop-Transcript | Out-Null }
}
exit $exitCode
