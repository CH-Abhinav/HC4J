param(
    [string]$Version = "latest",
    [string]$InstallDir = "$env:LOCALAPPDATA\hc4x\bin",
    [string]$Repo = "CH-Abhinav/HC4X",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$arch = if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq [System.Runtime.InteropServices.Architecture]::Arm64) {
    "aarch64"
} else {
    "x86_64"
}
$classifier = "windows-$arch"

if ($Version -eq "latest") {
    if ($DryRun) {
        $tag = "v0.1.0"
    } else {
        $apiUrl = "https://api.github.com/repos/$Repo/releases/latest"
        $release = Invoke-RestMethod -Uri $apiUrl -Headers @{ "User-Agent" = "hc4x-installer" }
        $tag = $release.tag_name
        if (-not $tag) {
            throw "Failed to resolve latest release tag from $apiUrl"
        }
    }
} else {
    $tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
}

$archive = "hc4x-$tag-$classifier.zip"
$url = "https://github.com/$Repo/releases/download/$tag/$archive"
$shaUrl = "$url.sha256"

if ($DryRun) {
    Write-Output "classifier=$classifier"
    Write-Output "tag=$tag"
    Write-Output "archive_url=$url"
    Write-Output "sha256_url=$shaUrl"
    Write-Output "install_dir=$InstallDir"
    exit 0
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hc4x-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    $zipPath = Join-Path $tmpDir $archive
    $shaPath = Join-Path $tmpDir "$archive.sha256"

    Write-Host "[hc4x] downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing
    Invoke-WebRequest -Uri $shaUrl -OutFile $shaPath -UseBasicParsing

    $expectedSha = ((Get-Content -Raw $shaPath).Trim().Split()[0]).ToLowerInvariant()
    $actualSha = (Get-FileHash -Algorithm SHA256 -Path $zipPath).Hash.ToLowerInvariant()
    if ($expectedSha -ne $actualSha) {
        throw "SHA-256 verification failed: expected $expectedSha, got $actualSha"
    }

    $extractDir = Join-Path $tmpDir "extracted"
    Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
    $binFile = Get-ChildItem -Path $extractDir -Recurse -Filter "hc4x.exe" | Select-Object -First 1
    if (-not $binFile) {
        throw "Extracted archive did not contain hc4x.exe"
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item -Path $binFile.FullName -Destination (Join-Path $InstallDir "hc4x.exe") -Force
    Write-Host "[hc4x] installed $tag ($classifier) to $InstallDir\hc4x.exe"

    $pathParts = $env:PATH -split ';'
    if ($pathParts -notcontains $InstallDir) {
        Write-Host "[hc4x] add '$InstallDir' to your PATH to invoke 'hc4x' globally:"
        Write-Host "  `$env:PATH = `"$InstallDir;`$env:PATH`""
    }
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}
