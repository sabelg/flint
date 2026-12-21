# Used by Windows CI and release jobs. Other programs also install a command named mojo.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

function Test-MojoCompiler([string] $Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    $version = & $Path --version 2>&1
    return ($LASTEXITCODE -eq 0 -and ($version -match '^Mojo 1\.3(?:\.|\s|$)'))
}

$compiler = $null
if ($env:FLINT_MOJO_BIN) {
    if (-not (Test-MojoCompiler $env:FLINT_MOJO_BIN)) {
        throw 'FLINT_MOJO_BIN must point to the Modular Mojo 1.3 compiler.'
    }
    $compiler = (Resolve-Path -LiteralPath $env:FLINT_MOJO_BIN).Path
} else {
    foreach ($command in (Get-Command mojo -CommandType Application -All -ErrorAction SilentlyContinue)) {
        if (Test-MojoCompiler $command.Source) {
            $compiler = $command.Source
            break
        }
    }
    if (-not $compiler -and (Select-String -Path pixi.toml -Pattern '^\s*platforms\s*=.*win-64' -Quiet)) {
        pixi install --locked
        if ($LASTEXITCODE -ne 0) { throw 'Could not install the Windows Pixi environment.' }
        foreach ($candidate in (pixi run where.exe mojo)) {
            if (Test-MojoCompiler $candidate) {
                $compiler = $candidate
                break
            }
        }
        if (-not $compiler) { throw 'The Windows Pixi environment lacks the Mojo 1.3 compiler.' }
    }
}

if ($compiler) {
    Write-Host "Using Modular Mojo at $compiler"
    "FLINT_MOJO_BIN=$compiler" >> $env:GITHUB_ENV
    "mojo_bin=$compiler" >> $env:GITHUB_OUTPUT
    'has_native_mojo=true' >> $env:GITHUB_OUTPUT
} else {
    Write-Host 'Modular Mojo is unavailable. Running the Windows checks supported without a native compiler.'
    'has_native_mojo=false' >> $env:GITHUB_OUTPUT
}
exit 0
