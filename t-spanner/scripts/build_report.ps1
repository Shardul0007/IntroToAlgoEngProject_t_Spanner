Set-Location "$PSScriptRoot\..\report"

if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
  Write-Host "pdflatex not found. Install TeX (MiKTeX/TeX Live) to compile report/main.tex"
  exit 1
}

pdflatex main.tex
makeindex main
pdflatex main.tex
pdflatex main.tex

Write-Host "Report compiled: report/main.pdf"