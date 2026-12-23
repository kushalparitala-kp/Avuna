# setup.ps1 - one-time Windows setup for Avuna, then runs the eval.
# Run from PowerShell:
#   powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\OneDrive\Documents\Avuna\setup.ps1"

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

# The venv lives OUTSIDE OneDrive so OneDrive doesn't try to sync ~2 GB of packages
$venv = "$env:USERPROFILE\avuna-venv"
$py = "$venv\Scripts\python.exe"

if (!(Test-Path $py)) {
    Write-Host "Creating virtual environment at $venv ..."
    py -3.12 -m venv $venv
}

Write-Host "Installing packages (several minutes the first time, PyTorch is big) ..."
& $py -m pip install --upgrade pip --quiet
& $py -m pip install -r requirements.txt --quiet

if (!(Test-Path .env)) {
    # Template with blank values; fill them in Notepad and save
    Set-Content -Path .env -Value "PINECONE_API_KEY=`nGROQ_API_KEY=`nEDGAR_IDENTITY=" -Encoding ascii
}
if ((Get-Content .env -Raw) -match "PINECONE_API_KEY=\s*(\r?\n|$)") {
    Write-Host "Opening .env - fill in all three values after the = signs, save, close Notepad."
    Write-Host "EDGAR_IDENTITY is your name and email, e.g.  First Last you@example.com"
    Start-Process notepad .env -Wait
}

Write-Host "Running eval (output also saved to eval_output.txt) ..."
& $py eval.py 2>&1 | Tee-Object -FilePath eval_output.txt

Write-Host ""
Write-Host "Done. Tell Claude 'eval done'."
