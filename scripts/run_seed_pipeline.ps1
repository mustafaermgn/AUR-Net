# Ek tohum (43, 44) eğitim + değerlendirme iş akışı.
# Analiz planı: configs/publication_analysis_v2_seeds.json
# Her adım kaldığı yerden devam edebilir: tamamlanmış eğitimler ve değerlendirmeler yeniden kullanılır.
# Kullanım (D:\Datasets\AUR-Net dizininden):
#   powershell -ExecutionPolicy Bypass -File project\scripts\run_seed_pipeline.ps1

# Yerel programlarin stderr uyarilari betigi durdurmasin; basari LASTEXITCODE ile denetlenir.
$ErrorActionPreference = 'Continue'
$root = 'D:\Datasets\AUR-Net'
Set-Location $root
$py = Join-Path $root 'envs\aur-net\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$log = Join-Path $root ("project\outputs\logs\seed-pipeline-{0:yyyyMMdd-HHmm}.log" -f (Get-Date))
$experiments = @('e00_baseline', 'e07_aur_net', 'e01_anatomy', 'e02_uncertainty', 'e03_robustness',
                 'e04_anatomy_uncertainty', 'e05_anatomy_robustness', 'e06_uncertainty_robustness')

function Write-Log($text) {
    $line = '{0:yyyy-MM-dd HH:mm:ss}  {1}' -f (Get-Date), $text
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Invoke-Step($label, [string[]]$arguments) {
    Write-Log "BASLADI  $label"
    & $py -u @arguments 2>&1 | ForEach-Object { $t = "$_"; Write-Host $t; Add-Content -Path $log -Value $t -Encoding utf8 }
    if ($LASTEXITCODE -ne 0) { Write-Log "HATA ($LASTEXITCODE)  $label"; throw "Adim basarisiz: $label" }
    Write-Log "BITTI    $label"
}

function Test-Complete($run) {
    $state = Join-Path $root "project\outputs\experiments\$run\state.pt"
    if (-not (Test-Path $state)) { return $false }
    $out = & $py -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['complete'])" $state
    return ($out -eq 'True')
}

Write-Log "Is akisi basladi. Log: $log"

# 1) Kullanicinin baslattigi e07_aur_net_s43 egitiminin bitmesini bekle
while (-not (Test-Complete 'e07_aur_net_s43')) {
    Write-Log 'e07_aur_net_s43 egitimi suruyor; 2 dakika sonra yeniden kontrol'
    Start-Sleep -Seconds 120
}
Start-Sleep -Seconds 30  # egitim surecinin kilidi birakmasi icin

# 2) Tohum 43 birincil cift: degerlendirme + karsilastirma
Invoke-Step 'degerlendirme e07_aur_net s43' @('project\scripts\evaluate_experiments.py', 'evaluate', 'e07_aur_net', '--seed', '43')
Invoke-Step 'karsilastirma e07-e00 s43' @('project\scripts\evaluate_experiments.py', 'compare', 'e07_aur_net', 'e00_baseline', '--seed', '43')

# 3) Once tohum 44 birincil cifti, sonra kalan alti yapilandirma (43 ve 44)
$queue = @()
foreach ($e in 'e00_baseline', 'e07_aur_net') { $queue += , @($e, 44) }
foreach ($s in 43, 44) { foreach ($e in $experiments[2..7]) { $queue += , @($e, $s) } }

foreach ($item in $queue) {
    $e, $s = $item
    Invoke-Step "egitim $e s$s" @('project\scripts\train_experiments.py', $e, '--seed', "$s")
    Invoke-Step "degerlendirme $e s$s" @('project\scripts\evaluate_experiments.py', 'evaluate', $e, '--seed', "$s")
    if ($e -eq 'e07_aur_net' -and $s -eq 44) {
        Invoke-Step 'karsilastirma e07-e00 s44' @('project\scripts\evaluate_experiments.py', 'compare', 'e07_aur_net', 'e00_baseline', '--seed', '44')
    }
}

Write-Log 'TUM ADIMLAR TAMAMLANDI'
