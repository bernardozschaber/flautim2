# Ponto de entrada na Flautim 2.0 (main.py, autodetectado).
# Experimento federado do RetinaNet com a estrategia fedprox:
#   FedProx (Li et al. 2020): FedAvg + termo proximal (mu/2)*||w - w_global||^2 na perda local (RETINA_FL_MU, padrao 0.01).
#
# Todo o codigo do treino federado esta em federado.py, igual nas quatro
# pastas (fedavg, fedprox, fednova, fedbn); so este arquivo muda.
# Variaveis RETINA_FL_* e o desenho do experimento: ver federado.py e
# retinanet/federado/README.md.
import os

os.environ.setdefault("RETINA_FL_ESTRATEGIA", "fedprox")

import federado  # noqa: E402  (le a estrategia do ambiente ao importar)

if __name__ == "__main__":
    federado.main()
