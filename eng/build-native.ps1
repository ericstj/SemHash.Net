param(
    [string] $SourcePath = (Join-Path $PSScriptRoot '..\.upstream-usearch'),
    [string] $CMake = 'cmake'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$commit = 'a985f77553d2d58d5ef1516eafaae81480bb3c30'
if (-not (Test-Path $SourcePath)) {
    & git clone --quiet --depth 1 --branch v2.26.6 https://github.com/unum-cloud/usearch $SourcePath
    if ($LASTEXITCODE) { throw 'USEARCH source checkout failed.' }
}
$actual = & git -C $SourcePath rev-parse HEAD
if ($LASTEXITCODE -or $actual -ne $commit) { throw "Expected USEARCH source commit $commit; got $actual." }
if (& git -C $SourcePath status --porcelain --untracked-files=no) { throw 'USEARCH source has modifications.' }
if ([System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'X64') {
    throw 'This native build currently supports x64 hosts only.'
}
$rid = if ($IsWindows) { 'win-x64' } elseif ($IsLinux) { 'linux-x64' } else { throw 'Supported native hosts: Windows and Linux.' }
$build = Join-Path $root "artifacts\native-build-$rid"
$destination = Join-Path $root "native-assets\$rid\native"
$arguments = '-DUSEARCH_BUILD_TEST_CPP=OFF -DUSEARCH_BUILD_BENCH_CPP=OFF -DUSEARCH_BUILD_LIB_C=ON -DUSEARCH_USE_NUMKONG=OFF -DCMAKE_BUILD_TYPE=Release'
if ($IsWindows) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw 'MSVC C++ build tools are required.' }
    if ($CMake -eq 'cmake' -and -not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        $CMake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    }
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    $installer = Split-Path $vswhere
    & $env:ComSpec /c "set `"PATH=$installer;%PATH%`" && call `"$vcvars`" >nul && `"$CMake`" -S `"$SourcePath`" -B `"$build`" -G `"NMake Makefiles`" $arguments -DCMAKE_POLICY_DEFAULT_CMP0091=NEW -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DCMAKE_CXX_FLAGS_RELEASE=`"/O2 /Ob2 /DNDEBUG /fp:fast`" && `"$CMake`" --build `"$build`" --target usearch_c --config Release"
} else {
    & $CMake -S $SourcePath -B $build @($arguments.Split(' '))
    if ($LASTEXITCODE) { throw 'Native configure failed.' }
    & $CMake --build $build --target usearch_c --config Release --parallel 2
}
if ($LASTEXITCODE) { throw 'Native build failed.' }
New-Item -ItemType Directory -Force $destination | Out-Null
$filename = if ($IsWindows) { 'libusearch_c.dll' } else { 'libusearch_c.so' }
Copy-Item (Join-Path $build $filename) $destination -Force
Write-Host "Built USEARCH 2.26.6 ($commit) for $rid in $destination"
