param(
    [Parameter(Position = 0)]
    [string]$Command = "",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs = @()
)

$ErrorActionPreference = "Stop"

$InvocationLine = $MyInvocation.Line
$ProcessCommandLine = [Environment]::CommandLine

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = Join-Path $ProjectRoot ".venv"
$PythonExe = Join-Path $VenvPath "Scripts\python.exe"
$RequirementsFile = Join-Path $ProjectRoot "requirements.txt"

function Get-BasePythonCommand {
    $candidates = @("-3.12", "-3.11", "-3.10")
    foreach ($candidate in $candidates) {
        & py $candidate -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 10) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            return @("py", $candidate)
        }
    }

    throw "No se encontro Python 3.10, 3.11 o 3.12. MediaPipe no siempre soporta versiones mas nuevas como Python 3.13."
}

function Ensure-ProjectFolders {
    $folders = @(
        "datasets\asl\raw",
        "datasets\asl\processed",
        "datasets\sign_language_mnist\raw",
        "datasets\sign_language_mnist\processed",
        "datasets\lsa64\raw",
        "datasets\lsa64\processed",
        "datasets\wlasl\raw",
        "datasets\wlasl\processed",
        "datasets\lsec\raw",
        "datasets\lsec\collected",
        "datasets\lsec\processed",
        "models",
        "reports"
    )

    foreach ($folder in $folders) {
        New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot $folder) | Out-Null
    }
}

function Get-KaggleAuthStatus {
    $accessTokenPath = Join-Path $HOME ".kaggle\access_token"
    $legacyJsonPath = Join-Path $HOME ".kaggle\kaggle.json"

    if ($env:KAGGLE_API_TOKEN) {
        return "Kaggle auth: KAGGLE_API_TOKEN"
    }
    if (Test-Path $accessTokenPath) {
        return "Kaggle auth: %USERPROFILE%\.kaggle\access_token"
    }
    if (Test-Path $legacyJsonPath) {
        return "Kaggle auth: kaggle.json legacy"
    }
    return "Kaggle auth: no configurado. Usa KAGGLE_API_TOKEN o %USERPROFILE%\.kaggle\access_token."
}

function Ensure-Venv {
    if (-not (Test-Path $PythonExe)) {
        if (Test-Path $VenvPath) {
            Remove-Item -Recurse -Force $VenvPath
        }
        Write-Host "Creando entorno virtual..."
        $basePython = Get-BasePythonCommand
        & $basePython[0] $basePython[1] -m venv $VenvPath
    }
}

function Invoke-PythonScript {
    param(
        [string]$ScriptPath,
        [string[]]$ScriptArgs = @()
    )

    Ensure-Venv
    $env:PYTHONPATH = $ProjectRoot
    $env:PYTHONUNBUFFERED = "1"
    & $PythonExe $ScriptPath @ScriptArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

function Get-OptionValue {
    param(
        [string[]]$OptionArgs,
        [string]$Name,
        [string]$DefaultValue = ""
    )

    $index = [Array]::IndexOf($OptionArgs, $Name)
    if ($index -ge 0 -and $index + 1 -lt $OptionArgs.Length) {
        return $OptionArgs[$index + 1]
    }

    $escapedName = [Regex]::Escape($Name)
    $pattern = "$escapedName\s+(""[^""]+""|\S+)"
    foreach ($sourceLine in @($InvocationLine, $ProcessCommandLine)) {
        if (-not $sourceLine) {
            continue
        }
        $match = [Regex]::Match($sourceLine, $pattern)
        if ($match.Success) {
            return $match.Groups[1].Value.Trim('"')
        }
    }

    return $DefaultValue
}

function Show-Usage {
    @"
Comandos:
  .\launcher.ps1 help
  .\launcher.ps1 setup
  .\launcher.ps1 smoke-test
  .\launcher.ps1 list-datasets
  .\launcher.ps1 dataset-info --dataset asl_alphabet
  .\launcher.ps1 download --dataset asl_alphabet
  .\launcher.ps1 download-asl
  .\launcher.ps1 preprocess --dataset asl_alphabet
  .\launcher.ps1 train --dataset asl_alphabet --mode static
  .\launcher.ps1 evaluate --dataset asl_alphabet
  .\launcher.ps1 start --dataset asl_alphabet
  .\launcher.ps1 collect --dataset lsec --label hola
"@ | Write-Host
}

switch ($Command) {
    "" {
        Show-Usage
    }
    "help" {
        Show-Usage
    }
    "setup" {
        Ensure-ProjectFolders
        Ensure-Venv
        & $PythonExe -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        & $PythonExe -m pip install -r $RequirementsFile
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
    "smoke-test" {
        Ensure-ProjectFolders
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\smoke_test.py") $RemainingArgs
    }
    "list-datasets" {
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\datasets_cli.py") @("list")
    }
    "dataset-info" {
        $dataset = Get-OptionValue -OptionArgs $RemainingArgs -Name "--dataset"
        if (-not $dataset) {
            throw "Debes indicar --dataset."
        }
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\datasets_cli.py") @("info", "--dataset", $dataset)
    }
    "download" {
        $dataset = Get-OptionValue -OptionArgs $RemainingArgs -Name "--dataset"
        if (-not $dataset) {
            throw "Debes indicar --dataset."
        }
        Ensure-ProjectFolders
        Write-Host (Get-KaggleAuthStatus)
        $downloadArgs = @("--dataset", $dataset) + $RemainingArgs
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\download_kaggle_dataset.py") $downloadArgs
    }
    "download-asl" {
        Ensure-ProjectFolders
        Write-Host (Get-KaggleAuthStatus)
        $downloadArgs = @("--dataset", "asl_alphabet") + $RemainingArgs
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\download_kaggle_dataset.py") $downloadArgs
    }
    "preprocess" {
        $dataset = Get-OptionValue -OptionArgs $RemainingArgs -Name "--dataset"
        if (-not $dataset) {
            throw "Debes indicar --dataset asl o --dataset lsec."
        }
        if ($dataset -eq "lsa64" -or $dataset -eq "wlasl") {
            Invoke-PythonScript (Join-Path $ProjectRoot "scripts\preprocess_videos.py") @("--dataset", $dataset)
        }
        else {
            Invoke-PythonScript (Join-Path $ProjectRoot "scripts\preprocess_images.py") @("--dataset", $dataset)
            Invoke-PythonScript (Join-Path $ProjectRoot "scripts\preprocess_videos.py") @("--dataset", $dataset)
        }
    }
    "train" {
        $dataset = Get-OptionValue -OptionArgs $RemainingArgs -Name "--dataset"
        $mode = Get-OptionValue -OptionArgs $RemainingArgs -Name "--mode" -DefaultValue "static"
        if ($mode -ne "static") {
            throw "Por ahora solo se soporta --mode static."
        }
        if (-not $dataset) {
            throw "Debes indicar --dataset asl o --dataset lsec."
        }
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\train_static_model.py") @("--dataset", $dataset)
    }
    "evaluate" {
        $dataset = Get-OptionValue -OptionArgs $RemainingArgs -Name "--dataset"
        if (-not $dataset) {
            throw "Debes indicar --dataset asl o --dataset lsec."
        }
        Invoke-PythonScript (Join-Path $ProjectRoot "scripts\evaluate_model.py") @("--dataset", $dataset)
    }
    "start" {
        $pythonArgs = @("start") + $RemainingArgs
        Invoke-PythonScript (Join-Path $ProjectRoot "app\main.py") $pythonArgs
    }
    "collect" {
        $pythonArgs = @("collect") + $RemainingArgs
        Invoke-PythonScript (Join-Path $ProjectRoot "app\main.py") $pythonArgs
    }
    default {
        Show-Usage
        if ($Command) {
            throw "Comando no soportado: $Command"
        }
    }
}
