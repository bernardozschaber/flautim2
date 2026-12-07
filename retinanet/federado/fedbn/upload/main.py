# Ponto de entrada na Flautim 2.0 (main.py, autodetectado).
# Experimento federado do RetinaNet com a estrategia fedbn:
#   FedBN (Li et al. 2021): FedAvg sem as camadas BatchNorm, que ficam locais em cada cliente.
#
# Todo o codigo do treino federado esta em federado.py, igual nas quatro
# pastas (fedavg, fedprox, fednova, fedbn); so este arquivo muda.
# Variaveis RETINA_FL_* e o desenho do experimento: ver federado.py e
# retinanet/federado/README.md.
import os

os.environ.setdefault("RETINA_FL_ESTRATEGIA", "fedbn")

import federado  # noqa: E402  (le a estrategia do ambiente ao importar)

if __name__ == "__main__":
    federado.main()
