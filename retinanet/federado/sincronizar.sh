#!/usr/bin/env bash
# Copia o codigo comum de fedavg/upload para as outras estrategias.
# fedavg/upload e a fonte: edite la e rode este script. So o main.py
# (que fixa a estrategia e, nas pastas *_dp, liga a DP) e diferente em
# cada pasta; as pastas *_dp levam tambem o opacus no requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
COMUNS=(federado.py dp.py sementes.py tracker.py fl_common.py RetinaDataset.py RetinaExperiment.py RetinaModel.py requirements.txt)
for estrategia in fedprox fednova fedbn fedavg_dp fedprox_dp fednova_dp fedbn_dp fedavg_dp_controle; do
  for arquivo in "${COMUNS[@]}"; do
    cp "fedavg/upload/$arquivo" "$estrategia/upload/$arquivo"
  done
  if [[ "$estrategia" == *_dp* ]]; then
    printf '%s\n' "# privacidade diferencial (dp.py)" "opacus==1.6.0" >> "$estrategia/upload/requirements.txt"
  fi
  echo "$estrategia: ${#COMUNS[@]} arquivos copiados"
done
