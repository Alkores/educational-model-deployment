# Removes only the educational Compose project. Never runs global prune.
param([switch]$RemoveImage)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    docker compose -p educational-model-deployment down --remove-orphans --volumes
    if ($LASTEXITCODE -ne 0) { throw 'Compose cleanup failed.' }
    if ($RemoveImage) {
        docker image rm educational-model-deployment-wine:1.0.1
        if ($LASTEXITCODE -ne 0) { throw 'Image removal failed; another container may be using it.' }
    }
} finally { Pop-Location }
