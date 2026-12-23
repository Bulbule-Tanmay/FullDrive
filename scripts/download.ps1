# Downloads prebuilt llama.cpp (Windows x64 CUDA 12.4, MIT) and Qwen3.5 GGUF models (Apache 2.0).
# Safe to re-run: existing files are skipped, partial downloads resume via curl.exe.

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$LlamaDir = Join-Path $Root "bin\llama.cpp"
$PiperDir = Join-Path $Root "bin\piper"
$ModelsDir = Join-Path $Root "models"
$TempDir = Join-Path $Root "bin\_downloads"

New-Item -ItemType Directory -Force -Path $LlamaDir, $PiperDir, $ModelsDir, $TempDir | Out-Null

$LlamaTag = "b13639"
$LlamaBase = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
$PiperVoiceBase = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"

$Downloads = @(
    @{
        Name = "llama.cpp $LlamaTag CUDA 12.4 binaries"
        Url  = "$LlamaBase/llama-$LlamaTag-bin-win-cuda-12.4-x64.zip"
        Dest = Join-Path $TempDir "llama-$LlamaTag-bin-win-cuda-12.4-x64.zip"
        ExtractTo = $LlamaDir
        CheckFile = Join-Path $LlamaDir "llama-server.exe"
    },
    @{
        Name = "CUDA 12.4 runtime DLLs for llama.cpp"
        Url  = "$LlamaBase/cudart-llama-bin-win-cuda-12.4-x64.zip"
        Dest = Join-Path $TempDir "cudart-llama-bin-win-cuda-12.4-x64.zip"
        ExtractTo = $LlamaDir
        CheckFile = Join-Path $LlamaDir "cudart64_12.dll"
    },
    @{
        Name = "Qwen3.5-0.8B-Q4_K_M (fast model)"
        Url  = "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf"
        Dest = Join-Path $ModelsDir "Qwen3.5-0.8B-Q4_K_M.gguf"
    },
    @{
        Name = "Qwen3.5-0.8B mmproj-F16 (vision projector)"
        Url  = "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-F16.gguf"
        Dest = Join-Path $ModelsDir "Qwen3.5-0.8B-mmproj-F16.gguf"
    },
    @{
        Name = "Qwen3.5-4B-Q4_K_M (planner model)"
        Url  = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
        Dest = Join-Path $ModelsDir "Qwen3.5-4B-Q4_K_M.gguf"
    },
    @{
        Name = "Qwen3.5-4B mmproj-F16 (vision projector)"
        Url  = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf"
        Dest = Join-Path $ModelsDir "Qwen3.5-4B-mmproj-F16.gguf"
    },
    @{
        Name = "Whisper ggml-base.en.bin (English STT)"
        Url  = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
        Dest = Join-Path $ModelsDir "ggml-base.en.bin"
    },
    @{
        Name = "Piper TTS 2023.11.14-2 Windows x64"
        Url  = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip"
        Dest = Join-Path $TempDir "piper_windows_amd64.zip"
        ExtractTo = $PiperDir
        CheckFile = Join-Path $PiperDir "piper\piper.exe"
    },
    @{
        Name = "Piper voice en_US-lessac-medium.onnx"
        Url  = "$PiperVoiceBase/en_US-lessac-medium.onnx"
        Dest = Join-Path $ModelsDir "en_US-lessac-medium.onnx"
    },
    @{
        Name = "Piper voice en_US-lessac-medium.onnx.json"
        Url  = "$PiperVoiceBase/en_US-lessac-medium.onnx.json"
        Dest = Join-Path $ModelsDir "en_US-lessac-medium.onnx.json"
    }
)

foreach ($item in $Downloads) {
    if ($item.CheckFile -and (Test-Path $item.CheckFile)) {
        Write-Host "[skip] $($item.Name) already extracted"
        continue
    }
    if (-not $item.ExtractTo -and (Test-Path $item.Dest) -and ((Get-Item $item.Dest).Length -gt 0)) {
        Write-Host "[skip] $($item.Name) already downloaded"
        continue
    }

    Write-Host "[download] $($item.Name)"
    # -f fails on HTTP errors, -L follows redirects, -C - resumes partial files.
    & curl.exe -f -L -C - --retry 3 --retry-delay 2 -o $item.Dest $item.Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $($item.Name) (exit code $LASTEXITCODE)"
    }

    if ($item.ExtractTo) {
        Write-Host "[extract] $($item.Name) -> $($item.ExtractTo)"
        Expand-Archive -Path $item.Dest -DestinationPath $item.ExtractTo -Force
    }
}

# Remove downloaded zip archives after successful extraction to save disk space.
if (Test-Path $TempDir) {
    Remove-Item -Path $TempDir -Recurse -Force
}

Write-Host ""
Write-Host "All downloads complete."
Get-ChildItem $ModelsDir | Select-Object Name, @{N="SizeMB";E={[math]::Round($_.Length/1MB,1)}} | Format-Table -AutoSize
