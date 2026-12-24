param(
    [string]$OutputDir = ".crunch_staging"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StagePath = Join-Path $RepoRoot $OutputDir

# Keep staging folder strictly inside project root
if (-not $StagePath.StartsWith($RepoRoot.Path)) {
    throw "Refusing to stage outside project root: $StagePath"
}

if (Test-Path $StagePath) {
    Remove-Item -Path $StagePath -Recurse -Force
}
New-Item -ItemType Directory -Path $StagePath | Out-Null

$Items = @(
    "main.py",
    "requirements.txt",
    "Method description.md",
    "src",
    "integration",
    "configs"
)

foreach ($item in $Items) {
    $src = Join-Path $RepoRoot $item
    if (-not (Test-Path $src)) {
        throw "Required Crunch submission item missing: $src"
    }
    $dst = Join-Path $StagePath $item
    if ((Get-Item $src).PSIsContainer) {
        Copy-Item -Path $src -Destination $dst -Recurse -Force
        # Remove any Python caches inside staged copy
        Get-ChildItem -Path $dst -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
        Get-ChildItem -Path $dst -Recurse -File -Include "*.pyc","*.pyo" | Remove-Item -Force
    } else {
        Copy-Item -Path $src -Destination $dst -Force
    }
}

# Include optional resources/ directory if present
$resourcesSrc = Join-Path $RepoRoot "resources"
if (Test-Path $resourcesSrc) {
    Copy-Item -Path $resourcesSrc -Destination (Join-Path $StagePath "resources") -Recurse -Force
}

# Write minimal Crunch-only .gitignore inside staging directory (keeps GitHub .gitignore separate)
$StageGitIgnore = @"
__pycache__/
*.py[cod]
.env
.env.*
.crunch/
*.token
*.key
"@
Set-Content -Path (Join-Path $StagePath ".gitignore") -Value $StageGitIgnore -Encoding UTF8

Write-Host "Staged CrunchDAO submission files into: $StagePath"
Get-ChildItem -Path $StagePath -Recurse -File | ForEach-Object {
    Write-Host ("  " + $_.FullName.Substring($StagePath.Length + 1))
}
Write-Host ""
Write-Host "Next (manual, does NOT upload):"
Write-Host "  cd `"$StagePath`""
Write-Host "  crunch push --no-pip-freeze --dry --main-file main.py -m `"Dry run dual-branch baseline`""
Write-Host "(Note: run `crunch setup` once if `.crunch/` is not yet configured in the staging directory.)"
