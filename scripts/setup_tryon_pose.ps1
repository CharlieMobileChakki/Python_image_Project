param([string]$Python = ".venv/Scripts/python.exe")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $runtime = ".cache/tryon-pose/runtime"
    # Keep MediaPipe's OpenCV dependencies separate from the application's wheel.
    uv --cache-dir .cache/uv pip install --python $Python --target $runtime "mediapipe==0.10.32" "numpy==1.26.4" "opencv-contrib-python==4.11.0.86"
    if ($LASTEXITCODE -ne 0) { throw "MediaPipe installation failed." }

    $model = "models/tryon-pose/pose_landmarker_full.task"
    $sha256 = "5134A3AAD27A58B93DA0088D431F366DA362B44E3CCFBE3462B3827A839011B1"
    if (!(Test-Path $model) -or (Get-FileHash $model -Algorithm SHA256).Hash -ne $sha256) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $model) | Out-Null
        $download = "$model.download"
        Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" -OutFile $download
        if ((Get-FileHash $download -Algorithm SHA256).Hash -ne $sha256) { throw "Unexpected Pose Landmarker checksum." }
        Move-Item -LiteralPath $download -Destination $model -Force
    }
    Write-Output "Pose Landmarker Full CPU runtime and verified task are ready."
} finally {
    Pop-Location
}
