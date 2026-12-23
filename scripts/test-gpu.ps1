# Starts llama-server on localhost for Qwen3.5 0.8B and 4B, runs a test prompt on GPU,
# prints reply, prompt/generation speed, and VRAM usage, then shuts each server down.

param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [int]$GpuLayers = 99,
    [int]$ContextSize = 4096,
    [string]$Prompt = "In one short sentence, explain what a GPU is."
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $Root "bin\llama.cpp\llama-server.exe"
$ModelsDir = Join-Path $Root "models"
$LogsDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

if (-not (Test-Path $ServerExe)) {
    throw "llama-server.exe not found at $ServerExe. Run scripts/download.ps1 first."
}

function Get-VramUsedMiB {
    $out = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) {
        return $null
    }
    $parts = ($out | Select-Object -First 1).Split(",")
    return @{
        UsedMiB  = [int]($parts[0].Trim())
        TotalMiB = [int]($parts[1].Trim())
    }
}

$Models = @(
    @{
        Label  = "Qwen3.5-0.8B-Q4_K_M (fast)"
        Path   = Join-Path $ModelsDir "Qwen3.5-0.8B-Q4_K_M.gguf"
        Mmproj = Join-Path $ModelsDir "Qwen3.5-0.8B-mmproj-F16.gguf"
    },
    @{
        Label  = "Qwen3.5-4B-Q4_K_M (planner)"
        Path   = Join-Path $ModelsDir "Qwen3.5-4B-Q4_K_M.gguf"
        Mmproj = Join-Path $ModelsDir "Qwen3.5-4B-mmproj-F16.gguf"
    }
)

$BaseUrl = "http://${HostAddr}:${Port}"
$BaselineVram = Get-VramUsedMiB
if ($BaselineVram) {
    Write-Host "Baseline VRAM: $($BaselineVram.UsedMiB) / $($BaselineVram.TotalMiB) MiB"
}

foreach ($m in $Models) {
    if (-not (Test-Path $m.Path)) { throw "Missing model file: $($m.Path)" }
    if (-not (Test-Path $m.Mmproj)) { throw "Missing mmproj file: $($m.Mmproj)" }

    Write-Host ""
    Write-Host "=== Testing $($m.Label) ==="
    $safeName = ($m.Label -replace '[^a-zA-Z0-9.-]', '_')
    $stdoutLog = Join-Path $LogsDir "server_${safeName}.out.log"
    $stderrLog = Join-Path $LogsDir "server_${safeName}.err.log"

    $argsList = @(
        "-m", $m.Path,
        "--mmproj", $m.Mmproj,
        "--host", $HostAddr,
        "--port", "$Port",
        "-ngl", "$GpuLayers",
        "-c", "$ContextSize",
        "--reasoning", "off"
    )

    $proc = Start-Process -FilePath $ServerExe -ArgumentList $argsList -PassThru -NoNewWindow `
        -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog

    try {
        # Wait up to 90 seconds for /health to report ok.
        $ready = $false
        $deadline = (Get-Date).AddSeconds(90)
        while ((Get-Date) -lt $deadline) {
            if ($proc.HasExited) {
                $errTail = (Get-Content $stderrLog -Tail 30 -ErrorAction SilentlyContinue) -join "`n"
                throw "llama-server exited early (code $($proc.ExitCode)):`n$errTail"
            }
            try {
                $h = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 2
                if ($h.status -eq "ok") {
                    $ready = $true
                    break
                }
            } catch {
                # Still loading.
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $ready) {
            throw "Timed out waiting for llama-server /health on $BaseUrl"
        }

        $vramLoaded = Get-VramUsedMiB
        $body = @{
            messages = @(
                @{ role = "user"; content = $Prompt }
            )
            temperature = 0.7
            top_p = 0.8
            max_tokens = 128
            chat_template_kwargs = @{ enable_thinking = $false }
        } | ConvertTo-Json -Depth 5

        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $resp = Invoke-RestMethod -Method Post -Uri "$BaseUrl/v1/chat/completions" `
            -ContentType "application/json" -Body $body -TimeoutSec 60
        $sw.Stop()

        $reply = $resp.choices[0].message.content
        $timings = $resp.timings
        Write-Host "Reply      : $($reply.Trim())"
        Write-Host "Wall time  : $([math]::Round($sw.Elapsed.TotalSeconds, 2)) s"
        if ($timings) {
            Write-Host "Prompt eval: $([math]::Round($timings.prompt_per_second, 1)) tok/s ($($timings.prompt_n) tokens)"
            Write-Host "Generation : $([math]::Round($timings.predicted_per_second, 1)) tok/s ($($timings.predicted_n) tokens)"
        }
        if ($vramLoaded) {
            $delta = if ($BaselineVram) { $vramLoaded.UsedMiB - $BaselineVram.UsedMiB } else { $null }
            $deltaText = if ($null -ne $delta) { " (+$delta MiB over baseline)" } else { "" }
            Write-Host "VRAM used  : $($vramLoaded.UsedMiB) / $($vramLoaded.TotalMiB) MiB$deltaText"
        }
        $mmLine = Select-String -Path $stderrLog -Pattern "loaded multimodal model|offloaded .* layers|load_tensors:.*CUDA0" -ErrorAction SilentlyContinue | Select-Object -First 2
        if ($mmLine) {
            foreach ($line in $mmLine) { Write-Host "Server log : $($line.Line.Trim())" }
        }
    } finally {
        if (-not $proc.HasExited) {
            Stop-Process -Id $proc.Id -Force
            $proc.WaitForExit(5000) | Out-Null
        }
    }
}

Write-Host ""
Write-Host "GPU test finished."
