param(
    [Parameter(Mandatory = $true)]
    [string]$Config,

    [Parameter(Mandatory = $true)]
    [string]$Resume,

    [string]$ImageDir = "",
    [string]$ImFile = "",

    [Parameter(Mandatory = $true)]
    [string]$SaveDir,

    [string]$Device = "cuda",
    [double]$ScoreThr = 0.45,

    [switch]$UseHqSam,
    [string]$HqSamCheckpoint = "",
    [string]$HqSamModelType = "vit_l",

    [string]$BoundaryHeadCkpt = "",
    [switch]$RemoveBladeMarks,
    [switch]$SkipExisting,
    [switch]$DebugTrace
)

$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$entry = Join-Path $scriptPath "minimal_infer.py"

$argsList = @(
    $entry,
    "--config", $Config,
    "--resume", $Resume,
    "--save-dir", $SaveDir,
    "--device", $Device,
    "--score-thr", $ScoreThr
)

if ($ImageDir) {
    $argsList += @("--image-dir", $ImageDir)
}

if ($ImFile) {
    $argsList += @("--im-file", $ImFile)
}

if ($UseHqSam) {
    $argsList += "--use-hq-sam"
    if (-not $HqSamCheckpoint) {
        throw "UseHqSam enabled but HqSamCheckpoint is empty."
    }
    $argsList += @("--hq-sam-checkpoint", $HqSamCheckpoint, "--hq-sam-model-type", $HqSamModelType)
}

if ($BoundaryHeadCkpt) {
    $argsList += @("--boundary-head-ckpt", $BoundaryHeadCkpt)
}

if ($RemoveBladeMarks) {
    $argsList += "--remove-blade-marks"
}

if ($SkipExisting) {
    $argsList += "--skip-existing"
}

if ($DebugTrace) {
    $argsList += "--debug-trace"
}

python @argsList
