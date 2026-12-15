$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$Host.UI.RawUI.WindowTitle = '字有回响 · 终端接龙'
# Use the terminal's actual viewport. Resizing RawUI can desynchronize ConPTY.
try {
    $node = (Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    if (-not $node -and (Test-Path -LiteralPath 'D:\nodejs\nodejs\node.exe')) { $node = 'D:\nodejs\nodejs\node.exe' }
    if (-not $node) { throw '没有找到 Node.js 20 或更高版本。' }
    Set-Location -LiteralPath $PSScriptRoot
    & $node (Join-Path $PSScriptRoot 'terminal.mjs')
    if ($LASTEXITCODE -ne 0) { [void](Read-Host '启动失败。按 Enter 关闭窗口') }
} catch { Write-Host $_.Exception.Message -ForegroundColor Red; [void](Read-Host '按 Enter 关闭窗口') }