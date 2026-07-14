Write-Host "============================================================"
Write-Host "Project Saraswati: End-to-End Training Demonstration"
Write-Host "============================================================"
Write-Host "This will build the tokenizers and train all 4 models sequentially."
Write-Host "You will see the live training progress, loss values, and metrics."
Write-Host ""

# Activate environment
. .\.venv\Scripts\Activate.ps1

Write-Host "`n[1/5] Building Tokenizers..." -ForegroundColor Cyan
python scripts/build_kannada_tokenizer.py
python scripts/build_translation_tokenizers.py
python scripts/prepare_tts_data.py

Write-Host "`n[2/5] Training ASR Model (Speech -> Text)..." -ForegroundColor Cyan
# Override epochs for fast demonstration
(Get-Content configs/asr_baseline.yaml) -replace 'epochs: \d+', 'epochs: 2' | Set-Content configs/asr_baseline.yaml
python scripts/train_kannada_asr.py configs/asr_baseline.yaml

Write-Host "`n[3/5] Training Translation Model (Kannada -> English)..." -ForegroundColor Cyan
(Get-Content configs/translation_kn_en.yaml) -replace 'epochs: \d+', 'epochs: 2' | Set-Content configs/translation_kn_en.yaml
python scripts/train_kn_en_translation.py

Write-Host "`n[4/5] Training Speaker Encoder (Voice Identity)..." -ForegroundColor Cyan
(Get-Content configs/speaker_encoder.yaml) -replace 'epochs: \d+', 'epochs: 2' | Set-Content configs/speaker_encoder.yaml
python scripts/train_speaker_encoder.py

Write-Host "`n[5/5] All models trained! Weights saved in checkpoints/ directory." -ForegroundColor Green
Write-Host "============================================================"
