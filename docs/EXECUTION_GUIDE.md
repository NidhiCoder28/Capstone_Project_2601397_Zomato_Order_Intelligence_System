# Final Project Execution Guide

Run from the repository root in VS Code PowerShell. The existing .venv, saved ETA/cancellation pipelines and threshold are required. Support also needs the cached local models and persisted Chroma index. No downloads are needed for these instructions.

## 1. Start the application

~~~powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH = (Get-Location).Path
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

Open [Swagger UI](http://127.0.0.1:8000/docs). Local Uvicorn is the verified deployment method.

## 2. Demonstrate the API

In a second VS Code terminal, open the repository root and initialize the environment again.

~~~powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH = (Get-Location).Path
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/info"
~~~

The verified health response is {"status":"ok"}. Info returns model metadata and the saved threshold.

### ETA and cancellation risk

~~~powershell
$order = @"
{
  "restaurant_id": 1,
  "order_ts": "2026-12-15 18:30:00",
  "city": "Pune",
  "items": 2,
  "order_value_inr": 450.0,
  "distance_km": 3.2,
  "weather": "clear",
  "payment_mode": "upi",
  "promo_used": 0
}
"@

Invoke-RestMethod -Method Post -Uri "$base/predict/eta" -ContentType "application/json" -Body $order
Invoke-RestMethod -Method Post -Uri "$base/predict/cancel-risk" -ContentType "application/json" -Body $order
~~~

| Endpoint | Response fields |
|---|---|
| ETA | eta_minutes, model_version |
| Cancellation | cancel_probability, flag, threshold, model_version |

The verified cancellation threshold is 0.12. API parity checks passed. The probability represents estimated risk.

### Customer support

~~~powershell
$support = '{"question":"How can I check the status of a delivery?"}'
Invoke-RestMethod -Method Post -Uri "$base/support/ask" -ContentType "application/json" -Body $support
~~~

Response fields include answer, refused, sources and guardrail_decisions. The selected security classifier may refuse legitimate requests.

## 3. Demonstrate saved Part C results

These commands display existing results without fitting models or recomputing metrics.

~~~powershell
Get-Content reports\partC_customer_intelligence.md
Select-String -Path reports\partC_customer_intelligence.md -Pattern "Segment|Dunn|PCA" -Context 0,4
Select-String -Path reports\partC_customer_intelligence.md -Pattern "Isolation Forest|Z-score|contamination" -Context 0,4
Select-String -Path reports\partC_customer_intelligence.md -Pattern "RMSE|recommendation|sparsity" -Context 0,4
~~~

| Demonstration | Verified result |
|---|---|
| Segmentation | K=3, Dunn=0.334182 |
| PCA | 3 components retain at least 95% variance |
| Z-score | F1=1.0 |
| Isolation Forest | F1=0.991667 |
| Recommendations | RMSE=1.005450 |
| Global baseline | RMSE=1.175105 |

These synthetic-data results do not establish live-data performance.

## 4. Optional verification

These commands perform checks using saved models. They are separate from normal application startup.

~~~powershell
& $py tests\api_checks.py
& $py mlops\pipeline_gates.py
~~~

The release gates previously passed. To demonstrate deliberate failure, run the following separately. The expected result is FAIL with exit code 1.

~~~powershell
& $py mlops\pipeline_gates.py --simulate-failure
~~~

## 5. Shutdown

Press Ctrl+C in the terminal running Uvicorn.

## 6. Troubleshooting

- Python not found — Check that .venv\Scripts\python.exe exists.
- Module not found — Run the environment initialization above from the project root.
- Port busy — Start Uvicorn with --port 8001 and update the URLs.
- Support refuses — The selected classifier can reject legitimate questions. Missing local model resources or Chroma also trigger a safe refusal.
- Offline resources missing — Check the existing local model cache and persisted Chroma index. This guide does not download models.
- Docker unavailable — The Dockerfile passed static review. Docker runtime remains unverified because the Linux engine could not start without WSL. Local Uvicorn and /health were verified.

Recommended demonstration order is Swagger, ETA, cancellation risk, support, saved Part C results and optional release gates.