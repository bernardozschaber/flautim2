"""Privacidade diferencial (DP-SGD com Opacus) no treino local dos clientes.

Ligado por RETINA_DP=1 (os main.py das pastas *_dp fazem isso). Vale
para as quatro estrategias:
- FedAvg e FedNova: nada muda no servidor (a agregacao e
  pos-processamento de modelos ja privatizados).
- FedProx: o termo proximal so depende dos pesos; entra no gradiente
  depois do corte e do ruido (somar_proximal), sem gastar privacidade.
- FedBN: com DP o BatchNorm fica congelado, entao o que fica local em
  cada cliente sao as camadas de normalizacao treinaveis (as GroupNorm
  das cabecas), mesma ideia do FedBN (chaves_normalizacao).
Cada cliente treina com DP-SGD: o gradiente de cada amostra e cortado
na norma C e o lote recebe ruido gaussiano N(0, (sigma*C)^2). O servidor
so ve modelos ja privatizados (DP local por cliente, sem confiar no
servidor).

Unidade de privacidade: a IMAGEM. Com RETINA_CROPS_PER_IMAGE=1 cada
imagem entra uma vez por epoca local (um recorte aleatorio), entao uma
amostra do DataLoader e uma imagem. Com 8 recortes por imagem a garantia
valeria por recorte, e para a imagem seria ~8x pior (privacidade de
grupo); por isso o main.py fixa 1 recorte e 8 epocas locais, o mesmo
numero de passos dos outros experimentos.

Contabilidade: RDP do Opacus, por cliente, acumulada nas 30 rodadas.
O sigma de cada cliente e calculado no inicio para gastar exatamente
o epsilon alvo ao fim do treino. O lote e montado por embaralhamento,
nao por amostragem de Poisson; o epsilon e o da analise com Poisson,
a aproximacao usual (e a do Opacus com poisson_sampling=False).

O que muda no modelo:
- BatchNorm vira FrozenBatchNorm2d (estatisticas do COCO fixas): o
  BatchNorm mistura amostras do lote e as medias moveis vazariam dados.
- So treina o que RETINA_DP_TREINAVEL diz (padrao: as cabecas). Menos
  parametros, menos ruido no total; o resto fica congelado e nem
  precisa trafegar.
- Sem AMP e sem o grad_clip global: o corte e por amostra.
- ReLU sem inplace (exigencia dos ganchos do Opacus).
"""

import math
import os

import torch
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d

from fl_common import RetinaError, log

ATIVO = os.getenv("RETINA_DP", "0").strip() == "1"
EPSILON = float(os.getenv("RETINA_DP_EPSILON", "8"))
DELTA = float(os.getenv("RETINA_DP_DELTA", "1e-3"))
CORTE = float(os.getenv("RETINA_DP_CLIP", "1.0"))
RUIDO = os.getenv("RETINA_DP_RUIDO", "").strip()  # sobrescreve o calculo pelo epsilon
TREINAVEL = os.getenv("RETINA_DP_TREINAVEL", "cabecas").strip().lower()
# Lote logico do DP-SGD: "" = batch_size dos hiperparametros; "cliente" =
# todas as imagens do cliente num passo (taxa de amostragem 1); ou um numero.
LOTE = os.getenv("RETINA_DP_LOTE", "").strip().lower()
# Imagens por forward/backward quando o lote logico e maior (so memoria;
# nao muda o resultado nem a privacidade).
MICROLOTE = int(os.getenv("RETINA_DP_MICROLOTE", "8"))

ESCOPOS = {
    # prefixos (dentro de RetinaModel) que continuam treinaveis
    "cabecas": ("detector.head.",),
    "fpn_cabecas": ("detector.head.", "detector.backbone.fpn."),
    "tudo": ("detector.",),
    # so as camadas finais das duas cabecas (+ as GroupNorm das cabecas,
    # para o FedBN ainda ter o que manter local): ~128 mil parametros
    "ultimas": (
        "detector.head.classification_head.cls_logits.",
        "detector.head.regression_head.bbox_reg.",
    ),
}


def config():
    return {
        "epsilon_alvo": None if RUIDO else EPSILON,
        "delta": DELTA,
        "corte_norma": CORTE,
        "ruido_fixo": float(RUIDO) if RUIDO else None,
        "treinavel": TREINAVEL,
        "lote": LOTE or "batch_size",
        "microlote": MICROLOTE,
        "unidade": "imagem",
    }


def sufixo(sep):
    """Rotulo do run no tracker/Pareto: +dp, ou +dp-sem-ruido no controle."""
    if not ATIVO:
        return ""
    if RUIDO and float(RUIDO) == 0.0:
        return f"{sep}dp-sem-ruido"
    return f"{sep}dp"


def lote_cliente(n_amostras, padrao):
    """Lote logico do cliente conforme RETINA_DP_LOTE."""
    if not LOTE:
        return int(padrao)
    if LOTE == "cliente":
        return int(n_amostras)
    return min(int(LOTE), int(n_amostras))


def congelar_batchnorm(modulo):
    """Troca cada BatchNorm2d por FrozenBatchNorm2d com os mesmos valores."""
    trocas = 0
    for nome, filho in list(modulo.named_children()):
        if isinstance(filho, nn.BatchNorm2d):
            fixo = FrozenBatchNorm2d(filho.num_features, eps=filho.eps)
            fixo.weight.copy_(filho.weight.detach())
            fixo.bias.copy_(filho.bias.detach())
            fixo.running_mean.copy_(filho.running_mean)
            fixo.running_var.copy_(filho.running_var)
            setattr(modulo, nome, fixo.to(filho.weight.device))
            trocas += 1
        else:
            trocas += congelar_batchnorm(filho)
    return trocas


def preparar_modelo(model):
    """Congela BN e o que fica fora do escopo; devolve os nomes treinaveis."""
    if TREINAVEL not in ESCOPOS:
        raise RetinaError(f"RETINA_DP_TREINAVEL={TREINAVEL}; use um de {sorted(ESCOPOS)}")
    trocas = congelar_batchnorm(model)
    # Os ganchos do Opacus embrulham a saida de cada camada; um ReLU
    # inplace logo depois a modificaria e o autograd recusa ("view ...
    # modified inplace").
    for modulo in model.modules():
        if isinstance(modulo, nn.ReLU):
            modulo.inplace = False
    prefixos = ESCOPOS[TREINAVEL]
    if TREINAVEL == "ultimas":
        normas = {
            f"{nome}." for nome, m in model.named_modules()
            if isinstance(m, nn.GroupNorm) and nome.startswith("detector.head.")
        }
        prefixos = prefixos + tuple(sorted(normas))
    treinaveis = []
    for nome, p in model.named_parameters():
        p.requires_grad_(nome.startswith(prefixos))
        if p.requires_grad:
            treinaveis.append(nome)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(
        f"fl/dp > modelo: {trocas} BatchNorm -> FrozenBatchNorm2d; escopo treinavel="
        f"{TREINAVEL} ({len(treinaveis)} tensores, {n:,} parametros)"
    )
    return treinaveis


def chaves_normalizacao(model):
    """Entradas do state_dict das GroupNorm treinaveis (as locais no FedBN com DP)."""
    chaves = set()
    for nome, modulo in model.named_modules():
        if isinstance(modulo, nn.GroupNorm) and any(p.requires_grad for p in modulo.parameters()):
            for sufixo in modulo.state_dict().keys():
                chaves.add(f"{nome}.{sufixo}" if nome else sufixo)
    return chaves


def somar_proximal(otimizador, parametros, referencia, mu):
    """FedProx com DP: soma mu*(w - w_global) ao gradiente ja privatizado.

    O DPOptimizer corta e soma ruido em pre_step() e so depois chama o
    passo do SGD. O termo proximal nao passa pelo gradiente por amostra
    (nao vem de nenhuma camada), e nem precisa: nao depende dos dados.
    """
    pre_step = otimizador.pre_step

    def pre_step_com_proximal(closure=None):
        seguir = pre_step(closure)
        if seguir:
            with torch.no_grad():
                for p, r in zip(parametros, referencia):
                    if p.grad is not None:
                        p.grad.add_(p - r, alpha=mu)
        return seguir

    otimizador.pre_step = pre_step_com_proximal


def embrulhar(model):
    """GradSampleModule: calcula o gradiente de cada amostra do lote."""
    from opacus import GradSampleModule

    return GradSampleModule(model, batch_first=True, loss_reduction="mean", strict=True)


class Contador:
    """Ruido e gasto de privacidade de um cliente ao longo das rodadas."""

    def __init__(self, n_amostras, lote, passos_totais):
        from opacus.accountants import RDPAccountant
        from opacus.accountants.utils import get_noise_multiplier

        self.n_amostras = int(n_amostras)
        self.lote = int(lote)
        self.taxa = min(1.0, self.lote / max(1, self.n_amostras))
        self.passos_totais = int(passos_totais)
        self.contador = RDPAccountant()
        self.passos_dados = 0
        if RUIDO:
            self.sigma = float(RUIDO)
        else:
            self.sigma = float(get_noise_multiplier(
                target_epsilon=EPSILON, target_delta=DELTA, sample_rate=self.taxa,
                steps=self.passos_totais, accountant="rdp",
            ))

    def otimizador(self, base):
        from opacus.optimizers import DPOptimizer

        opt = DPOptimizer(
            base, noise_multiplier=self.sigma, max_grad_norm=CORTE,
            expected_batch_size=self.lote, loss_reduction="mean",
        )

        # Com micro-lotes o Opacus divide por lote x (backwards acumulados)
        # e multiplica a taxa de amostragem pelo mesmo numero, como se cada
        # backward fosse um lote inteiro. Aqui um passo = um lote logico:
        # divide so pelo lote e contabiliza com a taxa do lote logico.
        def escalar():
            for p in opt.params:
                p.grad /= opt.expected_batch_size

        opt.scale_grad = escalar

        def contabilizar(otimizador):
            if self.sigma > 0:
                self.contador.step(noise_multiplier=self.sigma, sample_rate=self.taxa)
            self.passos_dados += 1

        opt.attach_step_hook(contabilizar)
        return opt

    def epsilon(self):
        if self.sigma == 0 and getattr(self, "passos_dados", 0):
            return math.inf  # controle sem ruido: nenhuma garantia
        if not self.contador.history:
            return 0.0
        return float(self.contador.get_epsilon(DELTA))


def passos_totais(n_amostras, lote, rodadas, epocas_locais):
    return rodadas * epocas_locais * math.ceil(n_amostras / lote)
