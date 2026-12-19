<#
.SYNOPSIS
    Flint Engine v5+ Windows SDK Installer (`tools/install.ps1`).
.DESCRIPTION
    Downloads the official `flint-sdk-<version>-windows-x86_64.zip` archive and its
    `.sha256` manifest (or installs from a local `-ArchivePath`), verifies SHA-256
    fail-closed via `Get-FileHash -Algorithm SHA256`, extracts into
    `%LOCALAPPDATA%\flint`, and adds `%LOCALAPPDATA%\flint\bin` to the user PATH.
.EXAMPLE
    irm https://raw.githubusercontent.com/flint-engine/flint/main/tools/install.ps1 | iex
.EXAMPLE
    pwsh -File tools/install.ps1 -Version v0.12.0
.EXAMPLE
    pwsh -File tools/install.ps1 -ArchivePath .\flint-sdk-v0.12.0-windows-x86_64.zip -Sha256Path .\flint-sdk-v0.12.0-windows-x86_64.zip.sha256
#>
[CmdletBinding()]
param(
    [string]$Version = $(if ($env:FLINT_VERSION) { $env:FLINT_VERSION } else { "latest" }),
    [string]$Repo = $(if ($env:FLINT_RELEASE_REPO) { $env:FLINT_RELEASE_REPO } else { "flint-engine/flint" }),
    [string]$InstallDir = $(if ($env:FLINT_INSTALL_DIR) { $env:FLINT_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "flint" }),
    [string]$ArchivePath = "",
    [string]$Sha256Path = "",
    [string]$ExpectedSha256 = "",
    [switch]$NoPathUpdate
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Resolve-ReleaseTag {
    param([string]$RequestedVersion, [string]$GitHubRepo)
    if ($RequestedVersion -ne "latest") {
        return $RequestedVersion
    }
    $apiUrl = "https://api.github.com/repos/$GitHubRepo/releases/latest"
    $headers = @{ "User-Agent" = "flint-install-ps1" }
    if ($env:GITHUB_TOKEN) {
        $headers["Authorization"] = "Bearer $($env:GITHUB_TOKEN)"
    }
    $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers
    if (-not $release.tag_name) {
        throw "[Flint Install] Failed to resolve latest release tag from $apiUrl"
    }
    return [string]$release.tag_name
}

function Parse-Sha256Manifest {
    param([string]$ManifestPath, [string]$TargetFileName)
    if (-not (Test-Path -LiteralPath $ManifestPath)) {
        throw "[Flint Install] SHA-256 manifest not found: $ManifestPath"
    }
    $lines = Get-Content -LiteralPath $ManifestPath -Encoding UTF8
    foreach ($rawLine in $lines) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
            continue
        }
        $parts = $line -split "\s+", 2
        if ($parts.Length -ge 1 -and $parts[0] -match "^[0-9a-fA-F]{64}$") {
            if ($parts.Length -eq 1 -or -not $TargetFileName) {
                return $parts[0].ToLowerInvariant()
            }
            $entryName = $parts[1].Trim().TrimStart("*")
            if ($entryName -eq $TargetFileName -or (Split-Path -Leaf $entryName) -eq $TargetFileName) {
                return $parts[0].ToLowerInvariant()
            }
        }
    }
    throw "[Flint Install] Could not parse valid 64-hex SHA-256 entry from $ManifestPath"
}

function Assert-FileSha256 {
    param([string]$FilePath, [string]$ExpectedHex)
    $cleanExpected = $ExpectedHex.Trim().ToLowerInvariant()
    if ($cleanExpected -notmatch "^[0-9a-f]{64}$") {
        throw "[Flint Install] Invalid expected SHA-256 digest: '$ExpectedHex'"
    }
    $actualHex = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHex -ne $cleanExpected) {
        throw "[Flint Install] SHA-256 mismatch for $FilePath! expected=$cleanExpected actual=$actualHex"
    }
    Write-Host "[Flint Install] SHA-256 verified: $actualHex"
}

function Ensure-UserPathContains {
    param([string]$BinDir)
    $currentUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($null -eq $currentUserPath) {
        $currentUserPath = ""
    }
    $entries = @($currentUserPath -split ";" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $normalizedTarget = $BinDir.TrimEnd("\").ToLowerInvariant()
    $alreadyPresent = $false
    foreach ($entry in $entries) {
        if ($entry.TrimEnd("\").ToLowerInvariant() -eq $normalizedTarget) {
            $alreadyPresent = $true
            break
        }
    }
    if (-not $alreadyPresent) {
        $newUserPath = if ($entries.Count -gt 0) { ($entries + $BinDir) -join ";" } else { $BinDir }
        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
        Write-Host "[Flint Install] Added $BinDir to User PATH."
    } else {
        Write-Host "[Flint Install] $BinDir already present in User PATH."
    }
    $sessionEntries = @($env:Path -split ";" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $inSession = $false
    foreach ($entry in $sessionEntries) {
        if ($entry.TrimEnd("\").ToLowerInvariant() -eq $normalizedTarget) {
            $inSession = $true
            break
        }
    }
    if (-not $inSession) {
        $env:Path = "$BinDir;$env:Path"
    }
}

$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("flint-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tempDir -Force | Out-Null

try {
    $zipPath = ""
    $manifestPath = ""
    $zipLeaf = ""

    if (-not [string]::IsNullOrWhiteSpace($ArchivePath)) {
        $zipPath = (Resolve-Path -LiteralPath $ArchivePath).Path
        $zipLeaf = Split-Path -Leaf $zipPath
        $archiveDir = Split-Path -Parent $zipPath
        if (-not [string]::IsNullOrWhiteSpace($Sha256Path)) {
            $manifestPath = (Resolve-Path -LiteralPath $Sha256Path).Path
        } elseif (Test-Path -LiteralPath "$zipPath.sha256") {
            $manifestPath = "$zipPath.sha256"
        } elseif (Test-Path -LiteralPath (Join-Path $archiveDir "SHA256SUMS.txt")) {
            $manifestPath = Join-Path $archiveDir "SHA256SUMS.txt"
        }
    } else {
        $tag = Resolve-ReleaseTag -RequestedVersion $Version -GitHubRepo $Repo
        # Strip leading 'v'/'V' tag prefix to match release.yml artifact naming (`flint-sdk-<ver>-windows-x86_64.zip`).
        $ver = $tag -replace '^[vV]', ''
        $zipLeaf = "flint-sdk-$ver-windows-x86_64.zip"
        $baseUrl = "https://github.com/$Repo/releases/download/$tag"
        $zipUrl = "$baseUrl/$zipLeaf"
        $sumsUrl = "$baseUrl/SHA256SUMS.txt"
        $shaUrl = "$baseUrl/$zipLeaf.sha256"
        $zipPath = Join-Path $tempDir $zipLeaf
        $manifestPath = Join-Path $tempDir "SHA256SUMS.txt"

        Write-Host "[Flint Install] Downloading $zipUrl ..."
        Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
        if ([string]::IsNullOrWhiteSpace($ExpectedSha256)) {
            Write-Host "[Flint Install] Downloading $sumsUrl ..."
            try {
                Invoke-WebRequest -Uri $sumsUrl -OutFile $manifestPath -UseBasicParsing
            } catch {
                Write-Host "[Flint Install] SHA256SUMS.txt unavailable, falling back to $shaUrl ..."
                $manifestPath = Join-Path $tempDir "$zipLeaf.sha256"
                Invoke-WebRequest -Uri $shaUrl -OutFile $manifestPath -UseBasicParsing
            }
        }
    }

    if ([string]::IsNullOrWhiteSpace($ExpectedSha256)) {
        if ([string]::IsNullOrWhiteSpace($manifestPath)) {
            throw "[Flint Install] Refusing unverified install: provide -ExpectedSha256 or a .sha256 manifest next to $zipPath"
        }
        $ExpectedSha256 = Parse-Sha256Manifest -ManifestPath $manifestPath -TargetFileName $zipLeaf
    }
    Assert-FileSha256 -FilePath $zipPath -ExpectedHex $ExpectedSha256

    $stageDir = Join-Path $tempDir "stage"
    New-Item -ItemType Directory -Path $stageDir -Force | Out-Null
    Write-Host "[Flint Install] Extracting $zipLeaf -> $InstallDir ..."
    Expand-Archive -LiteralPath $zipPath -DestinationPath $stageDir -Force

    # Unwrap single top-level directory inside the release zip if present
    $topItems = @(Get-ChildItem -LiteralPath $stageDir)
    $payloadRoot = $stageDir
    if ($topItems.Count -eq 1 -and $topItems[0].PSIsContainer) {
        $payloadRoot = $topItems[0].FullName
    }

    if (Test-Path -LiteralPath $InstallDir) {
        Remove-Item -LiteralPath $InstallDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    Copy-Item -Path (Join-Path $payloadRoot "*") -Destination $InstallDir -Recurse -Force

    $binDir = Join-Path $InstallDir "bin"
    New-Item -ItemType Directory -Path $binDir -Force | Out-Null

    # Create flint.cmd launcher shim pointing to tools/flint_cli.py if not already shipped in bin/
    $flintCmd = Join-Path $binDir "flint.cmd"
    if (-not (Test-Path -LiteralPath $flintCmd) -and (Test-Path -LiteralPath (Join-Path $InstallDir "tools\flint_cli.py"))) {
        $shimBody = "@echo off`r`nsetlocal`r`npython ""%~dp0..\tools\flint_cli.py"" %*`r`n"
        Set-Content -LiteralPath $flintCmd -Value $shimBody -Encoding ASCII
    }

    if (-not $NoPathUpdate) {
        Ensure-UserPathContains -BinDir $binDir
    }

    Write-Host "[Flint Install] Installed Flint SDK to $InstallDir"
    Write-Host "[Flint Install] Binaries & CLI available in $binDir (open a new terminal if PATH was updated)."
} finally {
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
