# Compares Qwen3.5 0.8B vs 4B on the same screenshot (PNG) with --mmproj.
# If -ImagePath is omitted, captures a temporary primary-screen screenshot (deleted on exit).

param(
    [string]$ImagePath = "",
    [string]$Prompt = "What is shown on this screen? If there is an error message, explain it concisely; otherwise summarise the visible content in 2 short sentences.",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8082,
    [int]$GpuLayers = 99,
    [int]$ContextSize = 4096
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $Root "bin\llama.cpp\llama-server.exe"
$ModelsDir = Join-Path $Root "models"
$LogsDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

$TempImage = $false
if (-not $ImagePath) {
    Add-Type -AssemblyName System.Windows.Forms, System.Drawing
    $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap($bounds.Width, $bounds.Height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
    $g.Dispose()
    $maxW = 1280
    if ($bmp.Width -gt $maxW) {
        $newH = [int][math]::Round($bmp.Height * ($maxW / $bmp.Width))
        $scaled = New-Object System.Drawing.Bitmap($bmp, $maxW, $newH)
        $bmp.Dispose()
        $bmp = $scaled
    }
    $ImagePath = Join-Path $LogsDir "_vision_compare_tmp.png"
    $bmp.Save($ImagePath, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    $TempImage = $true
}

$bytes = [System.IO.File]::ReadAllBytes($ImagePath)
$b64 = [System.Convert]::ToBase64String($bytes)
$dataUrl = "data:image/png;base64,$b64"
Write-Host "Image: $ImagePath ($([math]::Round($bytes.Length / 1KB, 1)) KB)"

$Models = @(
    @{
        Label  = "Qwen3.5-0.8B-Q4_K_M + mmproj-F16"
        Path   = Join-Path $ModelsDir "Qwen3.5-0.8B-Q4_K_M.gguf"
        Mmproj = Join-Path $ModelsDir "Qwen3.5-0.8B-mmproj-F16.gguf"
    },
    @{
        Label  = "Qwen3.5-4B-Q4_K_M + mmproj-F16"
        Path   = Join-Path $ModelsDir "Qwen3.5-4B-Q4_K_M.gguf"
        Mmproj = Join-Path $ModelsDir "Qwen3.5-4B-mmproj-F16.gguf"
    }
)

$BaseUrl = "http://${HostAddr}:${Port}"
$BaseVram = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()
Write-Host "Baseline VRAM: $BaseVram MiB"

try {
    foreach ($m in $Models) {
        Write-Host ""
        Write-Host "=== $($m.Label) ==="
        $outLog = Join-Path $LogsDir "vision_cmp.out.log"
        $errLog = Join-Path $LogsDir "vision_cmp.err.log"
        $proc = Start-Process -FilePath $ServerExe -PassThru -NoNewWindow `
            -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
            -ArgumentList @("-m", $m.Path, "--mmproj", $m.Mmproj, "--host", $HostAddr, "--port", "$Port", "-ngl", "$GpuLayers", "-c", "$ContextSize", "-np", "1", "--reasoning", "off")
        try {
            $ready = $false
            $deadline = (Get-Date).AddSeconds(90)
            while ((Get-Date) -lt $deadline) {
                if ($proc.HasExited) { throw "llama-server exited early (code $($proc.ExitCode))" }
                try {
                    $h = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 2
                    if ($h.status -eq "ok") { $ready = $true; break }
                } catch {}
                Start-Sleep -Milliseconds 400
            }
            if (-not $ready) { throw "Timed out waiting for llama-server" }

            $vram = (& nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | Select-Object -First 1).Split(",")
            $body = @{
                messages = @(
                    @{
                        role = "user"
                        content = @(
                            @{ type = "text"; text = $Prompt },
                            @{ type = "image_url"; image_url = @{ url = $dataUrl } }
                        )
                    }
                )
                temperature = 0.2
                max_tokens = 128
                chat_template_kwargs = @{ enable_thinking = $false }
            } | ConvertTo-Json -Depth 6

            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $resp = Invoke-RestMethod -Method Post -Uri "$BaseUrl/v1/chat/completions" `
                -ContentType "application/json" -Body $body -TimeoutSec 90
            $sw.Stop()

            Write-Host "Reply      : $($resp.choices[0].message.content.Trim())"
            Write-Host "Wall time  : $([math]::Round($sw.Elapsed.TotalSeconds, 2)) s"
            if ($resp.timings) {
                Write-Host "Prompt eval: $([math]::Round($resp.timings.prompt_per_second, 1)) tok/s ($($resp.timings.prompt_n) tokens)"
                Write-Host "Generation : $([math]::Round($resp.timings.predicted_per_second, 1)) tok/s ($($resp.timings.predicted_n) tokens)"
            }
            Write-Host "VRAM used  : $($vram[0].Trim()) / $($vram[1].Trim()) MiB (+$([int]$vram[0].Trim() - [int]$BaseVram) MiB)"
        } finally {
            if (-not $proc.HasExited) {
                Stop-Process -Id $proc.Id -Force
                $proc.WaitForExit(5000) | Out-Null
            }
        }
    }
} finally {
    if ($TempImage -and (Test-Path $ImagePath)) {
        Remove-Item $ImagePath -Force
    }
}
