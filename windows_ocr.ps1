param(
    [Parameter(Mandatory = $true)]
    [string]$Directory,
    [string]$Language = ''
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime

function Await($WinRtTask, $ResultType) {
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
        Where-Object {
            $_.Name -eq 'AsTask' -and
            $_.IsGenericMethod -and
            $_.GetParameters().Count -eq 1
        } |
        Select-Object -First 1
    $netTask = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait()
    return $netTask.Result
}

[void][Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime]

$engine = if ($Language) {
    $ocrLanguage = [Windows.Globalization.Language]::new($Language)
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($ocrLanguage)
} else {
    [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) {
    throw "Windows OCR language is unavailable: $Language"
}

$results = @()
Get-ChildItem -LiteralPath $Directory -Filter '*.png' | Sort-Object Name | ForEach-Object {
    try {
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($_.FullName)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocr = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $words = @()
        foreach ($line in $ocr.Lines) {
            foreach ($word in $line.Words) {
                $rect = $word.BoundingRect
                $words += [PSCustomObject]@{
                    text = $word.Text
                    x = [int]$rect.X
                    y = [int]$rect.Y
                    width = [int]$rect.Width
                    height = [int]$rect.Height
                }
            }
        }
        $results += [PSCustomObject]@{ file = $_.Name; text = $ocr.Text; words = $words; error = $null }
        $stream.Dispose()
        $bitmap.Dispose()
    }
    catch {
        $results += [PSCustomObject]@{ file = $_.Name; text = ''; words = @(); error = $_.Exception.Message }
    }
}

@($results) | ConvertTo-Json -Depth 5 -Compress
