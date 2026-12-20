#!/usr/bin/env bash
# Copia o codigo de optunaFocalF1/upload para sementes/upload.
# optunaFocalF1/upload e a fonte: edite la e rode este script. Em
# sementes/upload o main.py da busca vira centralizado.py, e o main.py
# proprio so fixa os hiperparametros e as sementes. sementes.py vem de
# ../federado/fedavg/upload (o mesmo lancador dos experimentos federados).
set -euo pipefail
cd "$(dirname "$0")"
for arquivo in fl_common.py tracker.py RetinaDataset.py RetinaExperiment.py RetinaModel.py requirements.txt; do
  cp "optunaFocalF1/upload/$arquivo" "sementes/upload/$arquivo"
done
cp optunaFocalF1/upload/main.py sementes/upload/centralizado.py
cp ../federado/fedavg/upload/sementes.py sementes/upload/sementes.py
echo "sementes: codigo sincronizado"
