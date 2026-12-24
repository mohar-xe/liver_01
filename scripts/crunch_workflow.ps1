param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("check", "setup-apikey", "dry-push", "push")]
    [string]$Action,

    [string]$ProjectName = "outside-quail",
    [string]$Message = "Dual-branch BODIPY + MitoTracker U-Net baseline",
    [switch]$ConfirmSubmit
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $RepoRoot

try {
    switch ($Action) {
        "check" {
            python scripts/verify_local.py
            exit $LASTEXITCODE
        }

        "setup-apikey" {
            if (-not (Get-Command crunch -ErrorAction SilentlyContinue)) {
                throw "crunch CLI not found. Run: pip install crunch-cli --upgrade"
            }
            Write-Host "Using persistent API key setup (never retries expired single-use setup tokens)."
            Write-Host "Copy/verify the exact setup command shown on https://hub.crunchdao.com/competitions/broad-liver-1/submit?projectName=$ProjectName"
            Write-Host "Do NOT paste your API key into chat or commit it to files."
            if (-not $env:CRUNCH_API_KEY) {
                $secure = Read-Host -Prompt "Paste CRUNCH_API_KEY (hidden)" -AsSecureString
                $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
                try {
                    $env:CRUNCH_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto($ptr)
                } finally {
                    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
                }
            }
            crunch setup broad-liver-1 $ProjectName --token $env:CRUNCH_API_KEY
            exit $LASTEXITCODE
        }

        "dry-push" {
            if (-not (Get-Command crunch -ErrorAction SilentlyContinue)) {
                throw "crunch CLI not found. Run: pip install crunch-cli --upgrade"
            }
            crunch push --no-pip-freeze --dry --main-file main.py -m $Message
            exit $LASTEXITCODE
        }

        "push" {
            if (-not $ConfirmSubmit) {
                throw "Refusing to push without -ConfirmSubmit. Run -Action check and -Action dry-push first."
            }
            if (-not (Test-Path "integration/mitotracker_branch.py")) {
                throw "Blocked: integration/mitotracker_branch.py is missing."
            }
            if (-not (Get-Command crunch -ErrorAction SilentlyContinue)) {
                throw "crunch CLI not found. Run: pip install crunch-cli --upgrade"
            }
            crunch push --no-pip-freeze --main-file main.py -m $Message
            exit $LASTEXITCODE
        }
    }
} finally {
    Pop-Location
}
