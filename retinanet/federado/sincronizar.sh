#!/usr/bin/env bash
# Copia o codigo comum de fedavg/upload para as outras estrategias.
# fedavg/upload e a fonte: edite la e rode este script. So o main.py
# (que fixa a estrategia) e diferente em cada pasta.
set -euo pipefail
cd "$(dirname "$0")"
COMUNS=(federado.py tracker.py fl_common.py RetinaDataset.py RetinaExperiment.py RetinaModel.py requirements.txt)
for estrategia in fedprox fednova fedbn; do
  for arquivo in "${COMUNS[@]}"; do
    cp "fedavg/upload/$arquivo" "$estrategia/upload/$arquivo"
  done
  echo "$estrategia: ${#COMUNS[@]} arquivos copiados"
done
