param(
  [string]$DatasetGlob = "datasets/generated/*/*.txt",
  [string]$TValues = "3,5,7"
)

Set-Location "$PSScriptRoot\.."

python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
python -m tspanner benchmark "$DatasetGlob" --t-values $TValues --out-csv metrics/benchmarks/benchmark.csv --plots-dir artifacts/plots

Write-Host "Pipeline complete."