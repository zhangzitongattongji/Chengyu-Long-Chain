$ErrorActionPreference = 'Stop'

# This launcher starts only a loopback service and uses a separate browser profile.
# It deliberately does not modify the user's ordinary browser profile or system PATH.
function Show-LaunchError {
    param([string]$Message)
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show(
            $Message, '成语接龙 · 启动失败',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error
        )
    } catch {
        $shellPopup = New-Object -ComObject WScript.Shell
        [void]$shellPopup.Popup($Message, 0, '成语接龙 · 启动失败', 16)
    }
}

function Get-AppHealth {
    param([string]$Address, [string]$Version)
    try {
        $health = Invoke-RestMethod -Uri ($Address + '/api/health') -TimeoutSec 1 -Method Get
        return ($health.app -eq 'chengyu-relay' -and $health.version -eq $Version)
    } catch {
        return $false
    }
}

try {
    $appDirectory = $PSScriptRoot
    $serverFile = Join-Path $appDirectory 'server.mjs'
    $localDirectory = Join-Path $appDirectory '.local'
    if (-not (Test-Path -LiteralPath $serverFile -PathType Leaf)) {
        throw '未找到 server.mjs。请先解压整个应用文件夹，再双击“启动成语接龙”。'
    }

    $appConfig = Get-Content -LiteralPath (Join-Path $appDirectory 'config.mjs') -Raw
    $versionMatch = [regex]::Match($appConfig, "export const APP_VERSION = '([^']+)';")
    $portMatch = [regex]::Match($appConfig, 'export const APP_PORT = (\d+);')
    if (-not $versionMatch.Success -or -not $portMatch.Success) {
        throw '无法从 config.mjs 读取应用版本或端口。'
    }
    $appVersion = $versionMatch.Groups[1].Value
    $appPort = [int]$portMatch.Groups[1].Value
    if (-not [string]::IsNullOrWhiteSpace($env:CHENGYU_PORT)) {
        $customPort = 0
        if (-not [int]::TryParse($env:CHENGYU_PORT, [ref]$customPort) -or $customPort -lt 1024 -or $customPort -gt 65535) {
            throw 'CHENGYU_PORT 必须是 1024 到 65535 之间的整数。'
        }
        $appPort = $customPort
    }
    $appAddress = 'http://127.0.0.1:' + $appPort
    [void][System.IO.Directory]::CreateDirectory($localDirectory)

    if (-not (Get-AppHealth -Address $appAddress -Version $appVersion)) {
        $nodeExecutable = $null
        $nodeCommand = Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $nodeCommand) {
            $nodeExecutable = $nodeCommand.Source
        }
        if (-not $nodeExecutable -and (Test-Path -LiteralPath 'D:\nodejs\nodejs\node.exe' -PathType Leaf)) {
            $nodeExecutable = 'D:\nodejs\nodejs\node.exe'
        }
        if (-not $nodeExecutable) {
            throw '没有找到 Node.js。请安装 Node.js 20 或更高版本后重新打开应用。当前电脑的默认运行位置是 D:\nodejs\nodejs\node.exe。'
        }

        $env:CHENGYU_PORT = [string]$appPort
        $startOptions = @{
            FilePath = $nodeExecutable
            ArgumentList = @('"' + $serverFile + '"')
            WorkingDirectory = $appDirectory
            WindowStyle = 'Hidden'
            RedirectStandardOutput = (Join-Path $localDirectory 'server.stdout.log')
            RedirectStandardError = (Join-Path $localDirectory 'server.stderr.log')
            PassThru = $true
        }
        $serviceProcess = Start-Process @startOptions
        $startupTimer = [System.Diagnostics.Stopwatch]::StartNew()
        $isReady = $false
        while ($startupTimer.Elapsed.TotalSeconds -lt 10) {
            if (Get-AppHealth -Address $appAddress -Version $appVersion) {
                $isReady = $true
                break
            }
            Start-Sleep -Milliseconds 250
        }
        if (-not $isReady) {
            throw ('本地服务未能在 10 秒内启动。端口 ' + $appPort + ' 可能已被其他程序占用，或应用文件不完整。请查看应用文件夹内 .local\server.stderr.log，然后重新打开。')
        }
    }

    $browserCandidates = @(
        (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path $env:LOCALAPPDATA 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe'),
        (Join-Path $env:LOCALAPPDATA 'Google\Chrome\Application\chrome.exe')
    )
    $browserExecutable = $browserCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if ($browserExecutable) {
        $profileDirectory = Join-Path $localDirectory 'browser-profile'
        $browserArguments = @(
            ('--app=' + $appAddress),
            ('--user-data-dir="' + $profileDirectory + '"'),
            '--no-first-run',
            '--no-default-browser-check',
            '--disable-extensions',
            '--disable-sync'
        )
        # This is the user-facing app window and must remain visible.
        Start-Process -FilePath $browserExecutable -ArgumentList $browserArguments -WorkingDirectory $appDirectory
    } else {
        # A default-browser tab is the fallback only when Edge and Chrome are absent.
        Start-Process -FilePath $appAddress
    }
} catch {
    Show-LaunchError -Message $_.Exception.Message
    exit 1
}
