"""Treino federado do RetinaNet (FedAvg, FedProx, FedNova, FedBN) na Flautim 2.0.

Parte do experimento centralizado que foi validado
(retinanet/centralizado/optunaFocalF1, job tbdataset3): mesmo dataset,
mesmos splits treino/validacao/teste (139/20/40, semente 42), mesmo
modelo, mesma perda, mesma avaliacao (protocolo da tese) e os
hiperparametros do vencedor daquela busca (trial 9). Muda so o treino:
os dados de treino sao divididos entre clientes e o servidor agrega.

Simulacao: os clientes treinam em sequencia, num processo so e na
mesma GPU, cada um com o seu proprio otimizador e os seus dados; o
"envio" do modelo e uma copia do state_dict na CPU, contabilizada em
bytes pelo tracker como se trafegasse pela rede (fp32, sem compressao).

Clientes (RETINA_FL_PARTICAO):
  - "lamina" (padrao): cada laminas S1..S8 pertence a um cliente, como
    se cada laboratorio tivesse as suas laminas (nao-IID: coloracao,
    foco e densidade de bacilos variam por lamina). As 8 laminas sao
    repartidas entre os N clientes equilibrando o numero de imagens de
    treino; so vale para N <= 8.
  - "iid": imagens sorteadas igualmente entre os clientes.
Validacao e teste usam as mesmas 20 e 40 imagens do centralizado. No
FedBN cada imagem de validacao/teste e avaliada pelo modelo do cliente
dono da lamina (o BN e local); nas demais, pelo modelo global.

Estrategias:
  - fedavg: media dos pesos ponderada pelo numero de imagens de treino.
  - fedprox: fedavg + termo (mu/2)*||w - w_global||^2 na perda local.
  - fednova: media das atualizacoes normalizadas pelo numero de passos
    locais (com a correcao do momentum do artigo, Wang et al. 2020).
  - fedbn: fedavg sem as camadas BatchNorm, que ficam locais em cada
    cliente (Li et al. 2021); o backbone ResNet-50 do RetinaNet v2 tem 53.

Taxa de aprendizado: o mesmo aquecimento + cosseno do centralizado,
estendido sobre todas as rodadas (o progresso de cada passo local e a
fracao do treino total); o otimizador (e o momentum) recomeca a cada
rodada, como em cliente real.

Orcamento padrao: 30 rodadas x 1 epoca local, o mesmo numero de
passagens pelos dados que as 30 epocas do retreino centralizado.
"""
import gc
import json
import math
import os
import platform
import re
import time
from collections import Counter, OrderedDict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchvision.models.detection.retinanet as tv_retinanet
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.detection import _utils as det_utils
from torchvision.ops import sigmoid_focal_loss

import RetinaDataset
import RetinaExperiment
import RetinaModel
import dp
import tracker as trk
from fl_common import CODE_DIR, OUTPUT_DIR, RetinaError, append_csv, etapa, log, log_erro

ESTRATEGIAS = ("fedavg", "fedprox", "fednova", "fedbn")
ESTRATEGIA = os.getenv("RETINA_FL_ESTRATEGIA", "fedavg").strip().lower()

# ------------------------------------------------------------------
# Dataset (igual ao centralizado)
# ------------------------------------------------------------------
DATASET_PATH = Path(os.getenv("RETINA_DATASET_PATH") or CODE_DIR / "Dataset")
TILE_SIZE = int(os.getenv("RETINA_TILE_SIZE", "640"))
TILE_OVERLAP = int(os.getenv("RETINA_TILE_OVERLAP", "128"))
CROPS_PER_IMAGE = int(os.getenv("RETINA_CROPS_PER_IMAGE", "8"))
TARGET_BOX = float(os.getenv("RETINA_TARGET_BOX", "40"))
SCALE = os.getenv("RETINA_SCALE")
SCALE = float(SCALE) if SCALE else None
# "auto": um worker por CPU da cota do pod, deixando 2 para o processo
# principal (treino, agregacao, tracker), no maximo 8. Definido em
# ajustar_threads(), depois de ler a cota.
NUM_WORKERS_PEDIDO = os.getenv("RETINA_NUM_WORKERS", "auto").strip().lower()
NUM_WORKERS = 0
SCORE_THRESHOLD = float(os.getenv("RETINA_SCORE_THRESHOLD", "0.5"))
EVAL_IOU = float(os.getenv("RETINA_EVAL_IOU", "0.1"))
MAX_IMAGES = os.getenv("RETINA_MAX_IMAGES")
MAX_IMAGES = int(MAX_IMAGES) if MAX_IMAGES else None
SEED = int(os.getenv("RETINA_SEED", "42"))
EXCLUDE_IMAGES = [
    nome.strip()
    for nome in os.getenv("RETINA_EXCLUDE_IMAGES", "S4F18.jpg").split(",")
    if nome.strip()
]

# ------------------------------------------------------------------
# Federado
# ------------------------------------------------------------------
N_CLIENTES = int(os.getenv("RETINA_FL_CLIENTES", "5"))
RODADAS = int(os.getenv("RETINA_FL_RODADAS", "30"))
EPOCAS_LOCAIS = int(os.getenv("RETINA_FL_EPOCAS_LOCAIS", "1"))
PARTICAO = os.getenv("RETINA_FL_PARTICAO", "lamina").strip().lower()
MU = float(os.getenv("RETINA_FL_MU", "0.01"))
VAL_EVERY = max(1, int(os.getenv("RETINA_FL_VAL_EVERY", "1")))
ESCALABILIDADE_N = [
    int(x) for x in os.getenv("RETINA_FL_ESCALABILIDADE", "5,10").split(",") if x.strip()
]
ESCALABILIDADE_REPETICOES = int(os.getenv("RETINA_FL_ESCALABILIDADE_REPETICOES", "3"))

# Vencedor da busca centralizada na Flautim 2.0 (optunaFocalF1, trial 9).
PARAMS = {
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
}
if os.getenv("RETINA_PARAMS_JSON"):
    PARAMS.update(json.loads(os.environ["RETINA_PARAMS_JSON"]))


# ##################################################################
# Modelo (igual ao main.py do centralizado)
# ##################################################################
def aplicar_perda_focal(alpha, gamma):
    if not hasattr(tv_retinanet, "sigmoid_focal_loss"):
        raise RetinaError("esta versao do torchvision nao expoe sigmoid_focal_loss no modulo retinanet")
    tv_retinanet.sigmoid_focal_loss = partial(sigmoid_focal_loss, alpha=float(alpha), gamma=float(gamma))


def construir(dataset, params, model_path):
    aplicar_perda_focal(params["focal_alpha"], params["focal_gamma"])
    dataset.batch_size = int(params["batch_size"])
    model = RetinaModel.RetinaModel(
        tile_size=TILE_SIZE,
        architecture="retinanet",
        trainable_backbone_layers=int(params["trainable_layers"]),
        nms_thresh=float(params["nms_thresh"]),
    )
    model.detector.proposal_matcher = det_utils.Matcher(
        float(params["fg_iou"]), float(params["fg_iou"]) - 0.1, allow_low_quality_matches=True
    )
    experiment = RetinaExperiment.RetinaExperiment(
        model,
        dataset,
        epochs=RODADAS * EPOCAS_LOCAIS,
        learning_rate=float(params["learning_rate"]),
        momentum=float(params["momentum"]),
        weight_decay=float(params["weight_decay"]),
        warmup_steps=int(params["warmup_steps"]),
        grad_clip=float(params["grad_clip"]),
        merge_nms=float(params["merge_nms"]),
        score_threshold=SCORE_THRESHOLD,
        eval_iou=EVAL_IOU,
        model_path=model_path,
    )
    return model, experiment


def chaves_batchnorm(modelo):
    """Entradas do state_dict que pertencem a camadas BatchNorm."""
    chaves = set()
    for nome, modulo in modelo.named_modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
            for sufixo in modulo.state_dict().keys():
                chaves.add(f"{nome}.{sufixo}" if nome else sufixo)
    return chaves


def copiar_estado(modelo):
    return OrderedDict((k, v.detach().to("cpu", copy=True)) for k, v in modelo.state_dict().items())


# ##################################################################
# Clientes
# ##################################################################
def lamina(nome):
    achado = re.match(r"(S\d+)", nome)
    return achado.group(1) if achado else nome


def repartir_clientes(particoes, n, modo, semente):
    """{split: [nomes do cliente 0, ...]} e a descricao da divisao."""
    if modo == "lamina":
        laminas = sorted(
            {lamina(x) for nomes in particoes.values() for x in nomes},
            key=lambda l: (len(l), l),
        )
        if n > len(laminas):
            raise RetinaError(
                f"particao por lamina com {n} clientes, mas so ha {len(laminas)} laminas; "
                "use RETINA_FL_PARTICAO=iid ou menos clientes"
            )
        por_lamina = Counter(lamina(x) for x in particoes["train"])
        carga = [0] * n
        dono = {}
        # maior lamina primeiro, sempre para o cliente mais leve
        for nome in sorted(laminas, key=lambda l: (-por_lamina[l], len(l), l)):
            cliente = int(np.argmin(carga))
            dono[nome] = cliente
            carga[cliente] += por_lamina[nome]
        divisao = {
            split: [[x for x in nomes if dono[lamina(x)] == i] for i in range(n)]
            for split, nomes in particoes.items()
        }
        descricao = {
            i: sorted((l for l, c in dono.items() if c == i), key=lambda l: (len(l), l))
            for i in range(n)
        }
        return divisao, descricao
    if modo == "iid":
        sorteio = np.random.default_rng(semente)
        divisao = {}
        for split, nomes in particoes.items():
            embaralhados = list(nomes)
            sorteio.shuffle(embaralhados)
            divisao[split] = [embaralhados[i::n] for i in range(n)]
        return divisao, {i: ["iid"] for i in range(n)}
    raise RetinaError(f"RETINA_FL_PARTICAO desconhecida: {modo} (use lamina ou iid)")


class Cliente:
    def __init__(self, indice, nomes, dataset, comuns):
        self.indice = indice
        self.nomes = nomes
        self.n_treino = len(nomes["train"])
        self.treino = RetinaDataset.RetinaTorchDataset(
            nomes["train"], treinando=True, **{**comuns, "seed": SEED + 1 + indice}
        )
        self.validacao = RetinaDataset.RetinaTorchDataset(nomes["validation"], **comuns)
        self.teste = RetinaDataset.RetinaTorchDataset(nomes["test"], **comuns)
        self.dataset = dataset
        self.estado_bn = None  # FedBN

    def dataloader(self, rodada):
        gerador = torch.Generator()
        gerador.manual_seed(SEED * 1000 + rodada * 100 + self.indice)
        return DataLoader(
            self.treino,
            batch_size=self.dataset.batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            collate_fn=RetinaDataset.juntar_lote,
            generator=gerador,
            worker_init_fn=RetinaDataset.semear_worker if NUM_WORKERS > 0 else None,
        )


# ##################################################################
# Taxa de aprendizado: aquecimento + cosseno sobre o treino todo
# ##################################################################
def fator_lr(progresso, aquecimento):
    if progresso < aquecimento:
        return 0.001 + (1 - 0.001) * progresso / aquecimento
    resto = min(1.0, (progresso - aquecimento) / max(1e-12, 1 - aquecimento))
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * resto))


# ##################################################################
# Agregacao (servidor)
# ##################################################################
def coeficiente_fednova(passos, momentum):
    """a_i do FedNova para SGD com momentum (Wang et al. 2020, eq. do apendice)."""
    if passos <= 0:
        return 1.0
    if momentum <= 0:
        return float(passos)
    rho = float(momentum)
    return (passos - rho * (1 - rho ** passos) / (1 - rho)) / (1 - rho)


def agregar(estrategia, estado_global, resultados, chaves_enviadas, chaves_parametro):
    """Novo estado global a partir dos estados locais dos clientes."""
    total = float(sum(r["n_treino"] for r in resultados))
    pesos = [r["n_treino"] / total for r in resultados]
    novo = OrderedDict(estado_global)
    if estrategia == "fednova":
        a = [r["a_fednova"] for r in resultados]
        tau_efetivo = sum(p * ai for p, ai in zip(pesos, a))
    for chave in chaves_enviadas:
        atual = estado_global[chave]
        locais = [r["estado"][chave] for r in resultados]
        if not atual.is_floating_point():
            # contadores (num_batches_tracked): maior valor
            novo[chave] = torch.stack(locais).max(dim=0).values
            continue
        if estrategia == "fednova" and chave in chaves_parametro:
            direcao = torch.zeros_like(atual)
            for p, ai, local in zip(pesos, a, locais):
                direcao.add_((atual - local) / ai, alpha=p)
            novo[chave] = atual - tau_efetivo * direcao
        else:
            media = torch.zeros_like(atual)
            for p, local in zip(pesos, locais):
                media.add_(local, alpha=p)
            novo[chave] = media
    return novo


# ##################################################################
# Experimento federado
# ##################################################################
class Federado:
    def __init__(self, dataset, estrategia):
        self.dataset = dataset
        self.estrategia = estrategia
        self.checkpoint = OUTPUT_DIR / "retinanet_bacilos.pt"
        self.model, self.exp = construir(dataset, PARAMS, self.checkpoint)
        self.device = self.exp.device
        self.model.to(self.device)
        self.modelo_dp = None
        if dp.ATIVO:
            if estrategia != "fedavg":
                # o termo do FedProx nao entra no gradiente por amostra e
                # o FedBN nao tem BN para manter local
                raise RetinaError(f"RETINA_DP=1 so foi implementado com fedavg (pedido: {estrategia})")
            treinaveis = set(dp.preparar_modelo(self.model))
            self.exp.amp = False  # gradiente por amostra em fp32
            self.exp.grad_clip = 0.0  # o corte passa a ser por amostra
            self.modelo_dp = dp.embrulhar(self.model)

        self.estado_global = copiar_estado(self.model)
        self.chaves_parametro = {n for n, _ in self.model.named_parameters()}
        self.chaves_bn = chaves_batchnorm(self.model)
        if estrategia == "fedbn":
            self.chaves_enviadas = [k for k in self.estado_global if k not in self.chaves_bn]
        elif dp.ATIVO:
            # o que esta congelado nunca muda: nao precisa trafegar
            self.chaves_enviadas = [k for k in self.estado_global if k in treinaveis]
        else:
            self.chaves_enviadas = list(self.estado_global)
        self.bytes_modelo = trk.bytes_do_estado(self.estado_global)
        self.bytes_enviados = trk.bytes_do_estado(self.estado_global, self.chaves_enviadas)
        self.n_parametros = sum(p.numel() for p in self.model.parameters())
        log(
            f"fl/srv > estrategia={estrategia}; modelo: {self.n_parametros:,} parametros, "
            f"state_dict={self.bytes_modelo / 1e6:.1f} MB; trafega por envio="
            f"{self.bytes_enviados / 1e6:.1f} MB ({len(self.chaves_enviadas)}/{len(self.estado_global)} "
            f"tensores; BatchNorm: {len(self.chaves_bn)} tensores"
            + (", locais" if estrategia == "fedbn" else ", agregados") + ")"
        )

        comuns = {
            "anotacoes": dataset.anotacoes,
            "caminhos_imagem": dataset.caminhos_imagem,
            "cache": dataset.cache,
            "tile_size": dataset.tile_size,
            "tile_overlap": dataset.tile_overlap,
            "crops_per_image": dataset.crops_per_image,
            "seed": SEED,
        }
        divisao, descricao = repartir_clientes(dataset.particoes, N_CLIENTES, PARTICAO, SEED)
        self.clientes = []
        for i in range(N_CLIENTES):
            nomes = {split: divisao[split][i] for split in divisao}
            log(
                f"fl/dados > cliente {i}: laminas={descricao[i]}, treino={len(nomes['train'])}, "
                f"validacao={len(nomes['validation'])}, teste={len(nomes['test'])} imagens"
            )
            if not nomes["train"]:
                log(f"fl/dados > AVISO cliente {i} sem imagens de treino; fica de fora")
                continue
            self.clientes.append(Cliente(i, nomes, dataset, comuns))
        if not self.clientes:
            raise RetinaError("nenhum cliente com imagens de treino")
        if dp.ATIVO:
            lote = int(PARAMS["batch_size"])
            for cliente in self.clientes:
                n = len(cliente.treino)
                cliente.dp = dp.Contador(n, lote, dp.passos_totais(n, lote, RODADAS, EPOCAS_LOCAIS))
                log(
                    f"fl/dp > cliente {cliente.indice}: {n} amostras, taxa de amostragem="
                    f"{cliente.dp.taxa:.3f}, {cliente.dp.passos_totais} passos, sigma="
                    f"{cliente.dp.sigma:.3f}, corte C={dp.CORTE}, alvo "
                    + (f"epsilon={dp.EPSILON} (delta={dp.DELTA})" if not dp.RUIDO else "sigma fixo")
                )
        if estrategia == "fedbn":
            for cliente in self.clientes:
                cliente.estado_bn = OrderedDict(
                    (k, self.estado_global[k].clone()) for k in self.chaves_bn
                )
        self.particao_validacao = dataset.validation()
        self.particao_teste = dataset.test()
        self.melhor_ap = -1.0
        self.melhor_rodada = 0
        self.melhor_limiar = SCORE_THRESHOLD
        self.comunicacao_acumulada = 0
        self.ultimos_resultados = None

        self.rastreador = trk.Rastreador(
            {
                "experimento": f"retinanet-federado-{estrategia}" + ("-dp" if dp.ATIVO else ""),
                "modelo": "RetinaNet R50-FPN v2",
                "estrategia": estrategia + ("+dp" if dp.ATIVO else ""),
                "dp": dp.config() if dp.ATIVO else None,
                "n_clientes": len(self.clientes),
                "particao": PARTICAO,
                "rodadas": RODADAS,
                "epocas_locais": EPOCAS_LOCAIS,
                "mu_fedprox": MU if estrategia == "fedprox" else None,
                "parametros_modelo": self.n_parametros,
                "tamanho_modelo_mb": self.bytes_modelo / 1e6,
                "mb_por_envio": self.bytes_enviados / 1e6,
                "hiperparametros": PARAMS,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            }
        )

    # --------------------------------------------------------------
    def _carregar(self, cliente=None):
        estado = OrderedDict(self.estado_global)
        if self.estrategia == "fedbn" and cliente is not None:
            estado.update(cliente.estado_bn)
        self.model.load_state_dict(estado, strict=True)
        self.model.to(self.device)

    def treinar_cliente(self, rodada, cliente):
        self._carregar(cliente)
        exp = self.exp
        parametros = [p for p in self.model.parameters() if p.requires_grad]
        exp.optimizer = torch.optim.SGD(
            parametros,
            lr=float(PARAMS["learning_rate"]),
            momentum=float(PARAMS["momentum"]),
            weight_decay=float(PARAMS["weight_decay"]),
        )
        exp.scaler = torch.amp.GradScaler("cuda", enabled=exp.amp)
        if dp.ATIVO:
            # antes do scheduler, que passa a agir sobre o DPOptimizer
            exp.optimizer = cliente.dp.otimizador(exp.optimizer)
        loader = cliente.dataloader(rodada)
        lotes = len(loader)
        passos_totais = RODADAS * EPOCAS_LOCAIS * lotes
        aquecimento = min(int(PARAMS["warmup_steps"]), max(1, passos_totais // 10)) / passos_totais
        inicio = (rodada - 1) * EPOCAS_LOCAIS * lotes
        exp.scheduler = torch.optim.lr_scheduler.LambdaLR(
            exp.optimizer, lambda passo: fator_lr((inicio + passo) / passos_totais, aquecimento)
        )
        exp.passos_otimizador = 0
        exp.perda_extra = None
        if self.estrategia == "fedprox" and MU > 0:
            referencia = [p.detach().clone() for p in parametros]

            def termo_proximal():
                return (MU / 2.0) * sum(
                    torch.sum((p.float() - r.float()) ** 2) for p, r in zip(parametros, referencia)
                )

            exp.perda_extra = termo_proximal

        exp.total_epochs = RODADAS * EPOCAS_LOCAIS
        perdas, tempos_epoca = [], []
        if self.modelo_dp is not None:
            exp.model = self.modelo_dp  # so no treino; avaliar/salvar usa o modelo puro
        try:
            with trk.Medidor() as medidor:
                for e in range(1, EPOCAS_LOCAIS + 1):
                    exp.current_epoch = (rodada - 1) * EPOCAS_LOCAIS + e - 1
                    t0 = time.perf_counter()
                    loss, metricas = exp.training_loop(loader)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    tempo = time.perf_counter() - t0
                    tempos_epoca.append(tempo)
                    perdas.append(loss)
                    self.rastreador.epoca({
                        "rodada": rodada, "cliente": cliente.indice, "epoca_local": e,
                        "tempo_s": tempo, "loss": loss, "lotes": lotes,
                    })
        finally:
            exp.model = self.model
        exp.perda_extra = None

        estado = copiar_estado(self.model)
        a = coeficiente_fednova(exp.passos_otimizador, PARAMS["momentum"])
        upload = trk.bytes_do_estado(estado, self.chaves_enviadas)
        if self.estrategia == "fednova":
            upload += 16  # passos locais e a_i (dois float64)
        download = self.bytes_enviados
        r = medidor.resultado
        self.rastreador.cliente({
            "rodada": rodada,
            "cliente": cliente.indice,
            "n_treino": cliente.n_treino,
            "lotes_por_epoca": lotes,
            "epocas": EPOCAS_LOCAIS,
            "passos_otimizador": exp.passos_otimizador,
            "loss": float(np.mean(perdas)),
            "lr_final": exp.optimizer.param_groups[0]["lr"],
            "tempo_treino_s": r["tempo_s"],
            "tempo_por_epoca_s": float(np.mean(tempos_epoca)),
            "pico_vram_alocada_mib": r["pico_vram_alocada_mib"],
            "pico_vram_reservada_mib": r["pico_vram_reservada_mib"],
            "pico_ram_mib": r["pico_ram_mib"],
            "delta_ram_mib": r["delta_ram_mib"],
            "energia_gpu_j": r["energia_gpu_j"],
            "potencia_media_w": r["potencia_media_w"],
            "download_bytes": download,
            "upload_bytes": upload,
            "download_mb": download / 1e6,
            "upload_mb": upload / 1e6,
            **({"dp_sigma": cliente.dp.sigma, "dp_epsilon": cliente.dp.epsilon()} if dp.ATIVO else {}),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.comunicacao_acumulada += download + upload
        return {
            "cliente": cliente,
            "n_treino": cliente.n_treino,
            "estado": estado,
            "a_fednova": a,
            "passos": exp.passos_otimizador,
            "loss": float(np.mean(perdas)),
            "bytes": download + upload,
        }

    def agregar_rodada(self, rodada, resultados):
        # A agregacao dura frações de segundo: amostra a RAM a cada 5 ms.
        with trk.Medidor(intervalo=0.005) as medidor:
            self.estado_global = agregar(
                self.estrategia, self.estado_global, resultados,
                self.chaves_enviadas, self.chaves_parametro,
            )
        if self.estrategia == "fedbn":
            for r in resultados:
                r["cliente"].estado_bn = OrderedDict((k, r["estado"][k]) for k in self.chaves_bn)
        m = medidor.resultado
        linha = {
            "rodada": rodada,
            "clientes": len(resultados),
            "tempo_agregacao_s": m["tempo_s"],
            "pico_ram_mib": m["pico_ram_mib"],
            "delta_ram_mib": m["delta_ram_mib"],
            # um servidor real guarda os N modelos recebidos + o global + o novo
            "memoria_modelos_mib": (len(resultados) + 2) * self.bytes_enviados / trk.MIB,
            "comunicacao_rodada_gb": sum(r["bytes"] for r in resultados) / 1e9,
            "comunicacao_acumulada_gb": self.comunicacao_acumulada / 1e9,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.estrategia == "fednova":
            linha["passos_locais"] = ";".join(str(r["passos"]) for r in resultados)
            linha["a_fednova"] = ";".join(f"{r['a_fednova']:.2f}" for r in resultados)
        self.rastreador.agregacao(linha)

    # --------------------------------------------------------------
    def inferir(self, nome_particao):
        """Registros de deteccao da validacao/teste com o modelo da rodada."""
        if self.estrategia != "fedbn":
            self._carregar()
            particao = self.particao_validacao if nome_particao == "validacao" else self.particao_teste
            return self.exp.inferir_particao(particao, nome_particao)
        registros = []
        for cliente in self.clientes:
            particao = cliente.validacao if nome_particao == "validacao" else cliente.teste
            if not particao.nomes:
                continue
            self._carregar(cliente)
            registros += self.exp.inferir_particao(particao, f"{nome_particao} c{cliente.indice}")
        return registros

    def validar(self, rodada):
        registros = self.inferir("validacao")
        metricas = self.exp.metricas(registros, SCORE_THRESHOLD)
        limiar, f1_limiar = self.exp.melhor_limiar(registros)
        metricas["BEST_THRESHOLD"] = limiar
        metricas["F1_BEST_THRESHOLD"] = f1_limiar
        log(f"fl/valid > rodada {rodada}: " + self.exp._formatar(metricas))
        if metricas["AP_VOC"] > self.melhor_ap:
            anterior = self.melhor_ap
            self.melhor_ap = metricas["AP_VOC"]
            self.melhor_rodada = rodada
            self.melhor_limiar = limiar
            self.salvar(self.checkpoint, rodada, limiar, metricas)
            log(
                f"fl/ckpt > nova melhor AP (IoU {EVAL_IOU}) na validacao: {anterior:.4f} -> "
                f"{self.melhor_ap:.4f} na rodada {rodada}; limiar escolhido={limiar:.2f}"
            )
        else:
            log(f"fl/ckpt > sem melhora: AP atual={metricas['AP_VOC']:.4f}, melhor={self.melhor_ap:.4f} (rodada {self.melhor_rodada})")
        return metricas

    def salvar(self, caminho, rodada, limiar, metricas=None):
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        conteudo = {
            "modelo": self.estado_global,
            "rodada": rodada,
            "limiar": limiar,
            "estrategia": self.estrategia,
            "metricas_validacao": metricas,
        }
        if self.estrategia == "fedbn":
            conteudo["bn_por_cliente"] = {c.indice: c.estado_bn for c in self.clientes}
        torch.save(conteudo, caminho)

    def carregar_melhor(self):
        conteudo = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.estado_global = conteudo["modelo"]
        if self.estrategia == "fedbn":
            for cliente in self.clientes:
                cliente.estado_bn = conteudo["bn_por_cliente"][cliente.indice]
        self.melhor_limiar = float(conteudo["limiar"])
        log(f"fl/ckpt > checkpoint da rodada {conteudo['rodada']} com limiar {self.melhor_limiar:.2f}")

    # --------------------------------------------------------------
    def executar(self):
        log(
            f"fl/srv > INICIO: {self.estrategia}, {len(self.clientes)} clientes ({PARTICAO}), "
            f"{RODADAS} rodadas x {EPOCAS_LOCAIS} epoca(s) local(is)"
            + (f", mu={MU}" if self.estrategia == "fedprox" else "")
        )
        for rodada in range(1, RODADAS + 1):
            t_rodada = time.time()
            log(f"fl/srv > ===== rodada {rodada}/{RODADAS} =====")
            resultados = []
            for cliente in self.clientes:
                resultados.append(self.treinar_cliente(rodada, cliente))
            self.agregar_rodada(rodada, resultados)
            self.ultimos_resultados = resultados

            linha = {
                "rodada": rodada,
                "train_loss": float(np.average(
                    [r["loss"] for r in resultados], weights=[r["n_treino"] for r in resultados]
                )),
                "lr": self.exp.optimizer.param_groups[0]["lr"],
            }
            if rodada % VAL_EVERY == 0 or rodada == RODADAS:
                metricas = self.validar(rodada)
                linha.update({f"val_{k}": float(v) for k, v in metricas.items()})
            linha["tempo_rodada_s"] = time.time() - t_rodada
            linha["comunicacao_acumulada_gb"] = self.comunicacao_acumulada / 1e9
            linha["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            append_csv(OUTPUT_DIR / "results.csv", linha)
            log(
                f"fl/srv > rodada {rodada}/{RODADAS} concluida em {linha['tempo_rodada_s']:.0f}s; "
                f"loss_treino={linha['train_loss']:.4f}"
                + (f", F1_val={linha['val_F1']:.4f}, AP_VOC_val={linha['val_AP_VOC']:.4f}" if "val_F1" in linha else "")
            )
        self.salvar(OUTPUT_DIR / "model_final.pt", RODADAS, self.melhor_limiar)

    def testar(self):
        log("fl/teste > avaliacao final no conjunto de teste")
        self.carregar_melhor()
        registros = self.inferir("teste")
        metricas = self.exp.metricas(registros, SCORE_THRESHOLD)
        log(f"fl/teste > limiar {SCORE_THRESHOLD:.2f} (tese): " + self.exp._formatar(metricas))
        if abs(self.melhor_limiar - SCORE_THRESHOLD) > 1e-9:
            ajustado = self.exp.metricas(registros, self.melhor_limiar)
            log(f"fl/teste > limiar {self.melhor_limiar:.2f} (escolhido na validacao): " + self.exp._formatar(ajustado))
            for chave in ("PRECISION", "RECALL", "F1", "AP_TESE"):
                metricas[f"{chave}_VAL_THRESHOLD"] = ajustado[chave]
            metricas["VAL_THRESHOLD"] = self.melhor_limiar
        metricas["MELHOR_RODADA"] = self.melhor_rodada
        log(
            "fl/teste > referencia centralizada (optunaFocalF1, Flautim 2.0): "
            "P=0.8546, R=0.8713, F1=0.8629, AP_TESE=0.8427, AP_VOC=0.9369"
        )
        return {k: float(v) for k, v in metricas.items()}

    def escalabilidade(self):
        """Tempo de agregacao com N clientes (estados reais, replicados se preciso)."""
        base = self.ultimos_resultados
        if not base:
            return
        for n in ESCALABILIDADE_N:
            replicados = [
                {**base[i % len(base)], "estado": OrderedDict(
                    (k, v.clone()) for k, v in base[i % len(base)]["estado"].items()
                )}
                for i in range(n)
            ]
            tempos, deltas = [], []
            for _ in range(max(1, ESCALABILIDADE_REPETICOES)):
                with trk.Medidor(intervalo=0.005) as medidor:
                    novo = agregar(self.estrategia, self.estado_global, replicados,
                                   self.chaves_enviadas, self.chaves_parametro)
                del novo
                tempos.append(medidor.resultado["tempo_s"])
                deltas.append(medidor.resultado["delta_ram_mib"])
            self.rastreador.escala({
                "n_clientes": n,
                "repeticoes": len(tempos),
                "tempo_agregacao_medio_s": float(np.mean(tempos)),
                "tempo_agregacao_desvio_s": float(np.std(tempos)),
                "delta_ram_mib": float(np.max(deltas)),
                "memoria_modelos_mib": (n + 2) * self.bytes_enviados / trk.MIB,
                "mb_recebidos": n * self.bytes_enviados / 1e6,
            })
            del replicados
            gc.collect()


# ##################################################################
# Ponto de entrada
# ##################################################################
def cpus_disponiveis():
    """CPUs que o processo pode usar de fato: cota do cgroup e afinidade.

    os.cpu_count() devolve os nucleos do no inteiro (224 na plataforma),
    mas o pod tem cota de 6 CPUs. Com 112 threads o kernel pausa o
    processo na maior parte de cada janela e a agregacao, que leva
    0,05 s, passou a levar 15-110 s.
    """
    limites = []
    if hasattr(os, "sched_getaffinity"):
        limites.append(len(os.sched_getaffinity(0)))
    try:  # cgroup v2: "<cota> <periodo>" ou "max <periodo>"
        cota, periodo = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if cota != "max":
            limites.append(math.ceil(int(cota) / int(periodo)))
    except Exception:
        try:  # cgroup v1
            cota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            periodo = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if cota > 0:
                limites.append(math.ceil(cota / periodo))
        except Exception:
            pass
    return max(1, min(limites)) if limites else (os.cpu_count() or 1)


def ajustar_threads():
    """Limita as threads do torch as CPUs disponiveis (RETINA_TORCH_THREADS sobrescreve)."""
    antes = torch.get_num_threads()
    pedido = os.environ.get("RETINA_TORCH_THREADS", "").strip()
    n = int(pedido) if pedido else cpus_disponiveis()
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(n)
    except RuntimeError:
        pass  # so pode ser definido antes de qualquer trabalho paralelo
    log(f"rtn/run > threads do torch: {antes} -> {torch.get_num_threads()}"
        + (" (RETINA_TORCH_THREADS)" if pedido else " (cota de CPU do pod)"))

    global NUM_WORKERS
    if NUM_WORKERS_PEDIDO in ("", "auto"):
        NUM_WORKERS = min(8, max(0, cpus_disponiveis() - 2))
    else:
        NUM_WORKERS = max(0, int(NUM_WORKERS_PEDIDO))
    log(f"rtn/run > workers do DataLoader de treino: {NUM_WORKERS}"
        + (" (auto: CPUs da cota - 2, max 8)" if NUM_WORKERS_PEDIDO in ("", "auto") else " (RETINA_NUM_WORKERS)"))


def diagnostico_ambiente():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ajustar_threads()
    log(
        "rtn/run > ambiente",
        details=(
            f"python={platform.python_version()} torch={torch.__version__} "
            f"cuda={torch.cuda.is_available()} cwd={os.getcwd()} codigo={CODE_DIR} output={OUTPUT_DIR}"
        ),
    )
    if torch.cuda.is_available():
        livre, total = torch.cuda.mem_get_info()
        log(f"rtn/run > gpu: {torch.cuda.get_device_name(0)}; VRAM livre={livre / 1024**3:.1f}/{total / 1024**3:.1f} GiB")
    else:
        log(
            "rtn/run > AVISO: torch nao enxerga GPU; o treino vai rodar na CPU "
            f"(torch {torch.__version__}, CUDA do torch={torch.version.cuda})"
        )
    # Registrar o que o processo tem de CPU (ver ajustar_threads).
    cota = ""
    try:
        cota = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except Exception:
        pass
    afinidade = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "?"
    log(
        f"rtn/run > cpu: os.cpu_count={os.cpu_count()}, afinidade={afinidade}, "
        f"cgroup cpu.max={cota or '?'}, torch threads={torch.get_num_threads()}"
    )
    variaveis = {k: v for k, v in sorted(os.environ.items()) if k.startswith("RETINA_")}
    log(f"rtn/run > variaveis RETINA_*: {variaveis or 'nenhuma (padroes)'}")


def montar_dataset():
    anotacao = DATASET_PATH / "Annotation.csv"
    imagens = DATASET_PATH / "images"
    faltando = [
        nome for nome, ok in (
            ("Dataset/", DATASET_PATH.is_dir()),
            ("Dataset/Annotation.csv", anotacao.is_file()),
            ("Dataset/images/", imagens.is_dir()),
        ) if not ok
    ]
    if faltando:
        log(f"rtn/run > ERRO FATAL: faltando no upload: {faltando} (procurado em {DATASET_PATH})")
        raise SystemExit(1)
    with etapa("construcao do Dataset", object="dataset"):
        return RetinaDataset.RetinaDataset(
            dataset_path=str(DATASET_PATH),
            tile_size=TILE_SIZE,
            tile_overlap=TILE_OVERLAP,
            crops_per_image=CROPS_PER_IMAGE,
            target_box_size=TARGET_BOX,
            scale=SCALE,
            max_images=MAX_IMAGES,
            batch_size=int(PARAMS["batch_size"]),
            num_workers=NUM_WORKERS,
            seed=SEED,
            excluir_imagens=EXCLUDE_IMAGES,
        )


def main():
    if ESTRATEGIA not in ESTRATEGIAS:
        log(f"rtn/run > ERRO FATAL: RETINA_FL_ESTRATEGIA={ESTRATEGIA}; use uma de {ESTRATEGIAS}")
        raise SystemExit(1)
    log(f"rtn/run > experimento federado: retinanet-{ESTRATEGIA}")
    diagnostico_ambiente()
    log(f"rtn/run > hiperparametros (optunaFocalF1 trial 9): {json.dumps(PARAMS)}")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    try:
        dataset = montar_dataset()
    except SystemExit:
        raise
    except Exception as erro:
        log_erro("falha ao construir o dataset", erro)
        raise SystemExit(1)

    with etapa("montar servidor e clientes", object="fl"):
        federado = Federado(dataset, ESTRATEGIA)

    treino_falhou = False
    try:
        with etapa(f"treino federado ({ESTRATEGIA})", object="fl"):
            federado.executar()
    except Exception:
        treino_falhou = True

    metricas = {}
    if federado.checkpoint.is_file():
        try:
            metricas = federado.testar()
            with open(OUTPUT_DIR / "test_metrics.json", "w") as arquivo:
                json.dump(
                    {"estrategia": ESTRATEGIA, "params": PARAMS, "rodadas": RODADAS,
                     "epocas_locais": EPOCAS_LOCAIS, "clientes": len(federado.clientes),
                     "particao": PARTICAO, "metricas": metricas},
                    arquivo, indent=2,
                )
        except Exception as erro:
            log_erro("falha ao avaliar o teste", erro)

    try:
        with etapa("escalabilidade da agregacao", object="tracker"):
            federado.escalabilidade()
    except Exception as erro:
        log_erro("falha na medicao de escalabilidade (o treino nao foi afetado)", erro)
    try:
        extras = {"melhor_rodada": federado.melhor_rodada, "treino_falhou": treino_falhou}
        if dp.ATIVO:
            gasto = {c.indice: c.dp.epsilon() for c in federado.clientes}
            extras["dp_epsilon_por_cliente"] = gasto
            extras["dp_epsilon_max"] = max(gasto.values())
            extras["dp_sigma_por_cliente"] = {c.indice: c.dp.sigma for c in federado.clientes}
            log(f"fl/dp > epsilon gasto por cliente (delta={dp.DELTA}): "
                + ", ".join(f"c{i}={e:.2f}" for i, e in gasto.items()))
        federado.rastreador.finalizar(metricas, extras)
    except Exception as erro:
        log_erro("falha ao gravar o resumo do tracker", erro)

    if treino_falhou:
        log("rtn/run > execucao finalizada COM ERRO no treino")
        raise SystemExit(1)
    log("rtn/run > execucao finalizada")
