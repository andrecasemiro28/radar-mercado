# Atualização semanal: coleta -> pipeline -> modelo -> publica no GitHub.
# Agendada no Agendador de Tarefas do Windows (ver README).
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\atualizacao_$(Get-Date -Format yyyy-MM-dd).log"

"=== Início $(Get-Date)" | Out-File $log -Encoding utf8
python -u coletor.py   *>> $log
python -u coletor_fotmob.py *>> $log
python -u pipeline.py  *>> $log
python -u modelo.py    *>> $log
if ($LASTEXITCODE -ne 0) { "!! modelo falhou, nada foi publicado" | Out-File $log -Append; exit 1 }
python -u ajuste_liga.py *>> $log
python -u atributos.py *>> $log
python -u achados.py *>> $log

git pull --rebase *>> $log
git add data/processed *>> $log
git commit -m "Dados atualizados em $(Get-Date -Format yyyy-MM-dd)" *>> $log
git push *>> $log
"=== Fim $(Get-Date)" | Out-File $log -Append -Encoding utf8
