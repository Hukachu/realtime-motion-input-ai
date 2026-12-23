param(
    [string]$Assets = (Join-Path $PSScriptRoot '../local'),
    [string]$Archive
)
$ErrorActionPreference = 'Stop'

# Iz arhive čitamo samo poznate resurse. Izvorni kod uvijek dolazi iz ovog projekta.
$required = @(
    'model.json', 'pose_landmarker_lite.task', 'vision_bundle.mjs',
    'vision_wasm_internal.js', 'vision_wasm_internal.wasm',
    'vision_wasm_nosimd_internal.js', 'vision_wasm_nosimd_internal.wasm'
)
if ($Archive) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Archive).ProviderPath)
    try {
        [IO.Directory]::CreateDirectory($Assets) | Out-Null
        foreach ($name in $required) {
            $target = Join-Path $Assets $name
            if (Test-Path -LiteralPath $target) { throw "Existing resource: $target" }
            $entry = @($zip.Entries | Where-Object {
                if ($name -eq 'model.json') { $_.FullName -match '^desktop/ui/models/[^/]+\.json$' }
                else { $_.Name -eq $name }
            })
            if ($entry.Count -ne 1) { throw "Expected one archive entry for $name" }
            if ($name -eq 'model.json') {
                # Za predikciju nisu potrebni identifikatori osoba ni konfiguracija treninga.
                $reader = [IO.StreamReader]::new($entry[0].Open())
                try { $model = $reader.ReadToEnd() | ConvertFrom-Json }
                finally { $reader.Dispose() }
                $inference = $model | Select-Object format, sample_hz, window, labels, mean, scale, leg_mask, members
                $json = $inference | ConvertTo-Json -Depth 12 -Compress
                [IO.File]::WriteAllText($target, $json, [Text.UTF8Encoding]::new($false))
            } else {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry[0], $target)
            }
        }
    } finally {
        $zip.Dispose()
    }
}

$Assets = (Resolve-Path -LiteralPath $Assets).ProviderPath
foreach ($name in $required) {
    if (!(Test-Path -LiteralPath (Join-Path $Assets $name) -PathType Leaf)) {
        throw "Missing $name in $Assets"
    }
}
if (Select-String -LiteralPath (Join-Path $Assets 'model.json') -Pattern '"(metadata|training_subjects)"\s*:' -Quiet) {
    throw 'Use the inference-only JSON exported by python -m motion.ensemble.'
}
dotnet publish "$PSScriptRoot/MotionLab.csproj" -c Release -o "$PSScriptRoot/dist" "-p:Assets=$Assets"
if ($LASTEXITCODE -ne 0) { throw "Publish failed" }

# Provjera pokreće lokalni server bez uključivanja kamere.
$log = Join-Path $PSScriptRoot 'obj/probe.log'
$check = Start-Process -WindowStyle Hidden -Wait -PassThru -FilePath "$PSScriptRoot/dist/MotionLab.exe" `
    -ArgumentList '--self-test' -RedirectStandardError $log
if ($check.ExitCode -ne 0) {
    Get-Content -LiteralPath $log
    throw "Motion Lab self-test failed"
}
Write-Output 'Motion Lab self-test passed'
