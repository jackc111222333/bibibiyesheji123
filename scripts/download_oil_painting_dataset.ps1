param(
    [string]$Dataset = "herbulaneum/oil-painting-images",
    [string]$DownloadDir = "E:\毕业设计\dataset\raw_downloads\oil_painting",
    [string]$ExtractDir = "E:\毕业设计\dataset\raw_downloads\oil_painting\extracted",
    [string]$PythonPath = "E:\毕业设计\.conda_env\python.exe",
    [string]$KaggleJsonPath = "$env:USERPROFILE\.kaggle\kaggle.json",
    [switch]$SkipExtract,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host "[INFO] $Message" -ForegroundColor Cyan
}

function Require-Path {
    param(
        [string]$Path,
        [string]$Label
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        throw "$Label 不存在: $Path"
    }
}

function Resolve-KaggleCommand {
    param([string]$PythonExe)

    if (Get-Command kaggle -ErrorAction SilentlyContinue) {
        return @{
            FilePath = "kaggle"
            ArgumentBuilder = {
                param([string[]]$Args)
                return $Args
            }
        }
    }

    if (-not (Test-Path -LiteralPath $PythonExe)) {
        throw "未找到 kaggle 命令，且 Python 解释器不存在: $PythonExe"
    }

    $probe = & $PythonExe -c "import kaggle" 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "未找到 kaggle 命令，也无法通过 $PythonExe 导入 kaggle 模块。请先安装: `"$PythonExe -m pip install kaggle`""
    }

    return @{
        FilePath = $PythonExe
        ArgumentBuilder = {
            param([string[]]$Args)
            return @("-m", "kaggle") + $Args
        }
    }
}

Write-Step "检查 Kaggle 凭据"
Require-Path -Path $KaggleJsonPath -Label "Kaggle 凭据文件"

Write-Step "准备下载目录"
New-Item -ItemType Directory -Path $DownloadDir -Force | Out-Null
if (-not $SkipExtract) {
    New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null
}

$datasetName = ($Dataset -split "/")[-1]
$zipPath = Join-Path $DownloadDir "$datasetName.zip"
$command = Resolve-KaggleCommand -PythonExe $PythonPath

$downloadArgs = @("datasets", "download", "-d", $Dataset, "-p", $DownloadDir)
if ($Force) {
    $downloadArgs += "--force"
}

Write-Step "开始下载数据集: $Dataset"
& $command.FilePath (& $command.ArgumentBuilder $downloadArgs)
if ($LASTEXITCODE -ne 0) {
    throw "Kaggle 下载失败，退出码: $LASTEXITCODE"
}

Require-Path -Path $zipPath -Label "下载后的压缩包"
Write-Step "下载完成: $zipPath"

if ($SkipExtract) {
    Write-Step "已跳过解压"
    exit 0
}

Write-Step "开始解压到: $ExtractDir"
Expand-Archive -LiteralPath $zipPath -DestinationPath $ExtractDir -Force
Write-Step "解压完成"

