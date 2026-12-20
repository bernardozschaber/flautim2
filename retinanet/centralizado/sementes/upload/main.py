# Ponto de entrada na Flautim 2.0 (main.py, autodetectado).
# Baseline centralizado do RetinaNet repetido com 5 sementes de treino,
# para comparar com as repeticoes federadas (mesmas sementes, mesmo split).
#
# Sem busca do Optuna: usa os hiperparametros vencedores da busca
# optunaFocalF1 (trial 9), os mesmos que os experimentos federados usam,
# e treina 30 epocas por semente. O codigo e o de optunaFocalF1
# (centralizado.py, copiado por ../sincronizar.sh).
#
# Cada semente grava em /output/seed_<s>/ (optuna/test_metrics.json,
# results.csv, tracker/). Para dividir em varios jobs, defina RETINA_SEEDS
# no job (ex.: "42,43" num e "44,45,46" no outro).
import json
import os
import runpy

os.environ.setdefault("RETINA_SEEDS", "42,43,44,45,46")
os.environ.setdefault("RETINA_EXPERIMENTO", "retinanet-centralizado-sementes")
os.environ.setdefault("RETINA_PARAMS_JSON", json.dumps({
    "trainable_layers": 5,
    "warmup_steps": 300,
    "learning_rate": 0.0019415041246955004,
    "momentum": 0.9481744067950815,
    "weight_decay": 0.0003462732784236152,
    "grad_clip": 5.0,
    "batch_size": 4,
    "focal_alpha": 0.6,
    "focal_gamma": 1.5,
    "fg_iou": 0.4,
    "nms_thresh": 0.3,
    "merge_nms": 0.25,
}))

import sementes  # noqa: E402

CODIGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "centralizado.py")

if __name__ == "__main__":
    if sementes.multiplas():
        sementes.rodar(CODIGO)
    runpy.run_path(CODIGO, run_name="__main__")
