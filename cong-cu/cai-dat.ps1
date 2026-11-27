[CmdletBinding()]
param([string]$Python='python', [string]$Wheelhouse)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
function Invoke-Checked([string]$exe,[string[]]$items) {
    & $exe @items
    if($LASTEXITCODE -ne 0){throw "Lệnh cài đặt dừng với mã $LASTEXITCODE"}
}
Push-Location -LiteralPath $root
try {
    $version= & $Python -c "import platform,struct; print(platform.python_version(),struct.calcsize('P')*8)"
    if($LASTEXITCODE -ne 0 -or $version -ne '3.11.3 64'){throw 'Chọn Python 3.11.3 64-bit. Có thể truyền -Python với đường dẫn python.exe.'}
    $py=Join-Path $root '.venv\Scripts\python.exe'
    if(!(Test-Path -LiteralPath $py -PathType Leaf)){Invoke-Checked $Python @('-m','venv','.venv')}
    Invoke-Checked $py @('-c',"import sys,struct; assert sys.version_info[:3]==(3,11,3) and struct.calcsize('P')==8; import tkinter")
    if($Wheelhouse){
        Invoke-Checked $py @('-m','pip','--isolated','install','--disable-pip-version-check','--no-index','--find-links',$Wheelhouse,'--only-binary=:all:','-r','requirements.txt')
    } else {
        Invoke-Checked $py @('-m','pip','--isolated','install','--disable-pip-version-check','--no-deps','--index-url','https://download.pytorch.org/whl/cu126','torch==2.13.0+cu126')
        Invoke-Checked $py @('-m','pip','--isolated','install','--disable-pip-version-check','--index-url','https://pypi.org/simple','--only-binary=:all:','-r','requirements.txt')
    }
    Invoke-Checked $py @('-m','pip','check')
    Invoke-Checked $py @('-c',"import numpy,torch,stable_baselines3,gymnasium;print('Python OK, Torch',torch.__version__,'CUDA available:',torch.cuda.is_available())")
} finally {Pop-Location}

