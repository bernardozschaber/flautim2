"""Tabelas, figuras e testes estatisticos da secao Results do artigo (RetinaNet).

Le apenas o que ja esta no repositorio:
  - federado/<estrategia>/outputs/seed_<s>/ (sementes 42-46, mesmo split)
  - centralizado/sementes/outputs/seed_<s>/ ou, enquanto elas nao existem, o
    run unico de centralizado/optunaFocalF1/outputs/ (semente 42)
  - federado/<estrategia>_dp/outputs/v1-2026-12-10/ (DP-SGD, epsilon = 8)

Uma estrategia sem nenhuma seed_<s> fica de fora ("--" nas tabelas): os
pilotos de 2026-12-07 nao entram, porque sao de semente unica e rodaram com
as threads do torch erradas (tempo e energia inflados). Para incluir runs
novos basta colocar as pastas no lugar e rodar o script de novo.

O output.txt traz, para cada uma das 40 imagens de teste, o numero de
bacilos anotados, de predicoes com score >= 0,5 e de acertos (IoU 0,1).
Isso basta para recalcular P/R/F1 micro, reamostrar por imagem
(bootstrap) e fazer testes pareados, sem rodar inferencia de novo.
No FedBN cada imagem e avaliada com o BN do cliente dono da lamina
(linhas "teste cK i/n"). O AP precisa dos scores de cada caixa, que o log nao guarda: os testes
estatisticos ficam no F1/recall/precisao no limiar 0,5.

Uso:
    python retinanet/ferramentas/resultados_artigo.py \\
        --figuras AuthorKit27__Version_190_/figures \\
        --tabelas AuthorKit27__Version_190_/tables \\
        --dados retinanet/ferramentas/artigo
"""
import argparse
import csv
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
CENTRAL = RAIZ / "centralizado/optunaFocalF1/outputs"
ESTRATEGIAS = ["fedavg", "fedprox", "fednova", "fedbn"]
NOMES = {"central": "Centralized", "fedavg": "FedAvg", "fedprox": "FedProx",
         "fednova": "FedNova", "fedbn": "FedBN"}
# Paleta categorica validada (a mesma do pareto.py), ordem fixa por estrategia.
CORES = {"fedavg": "#257de0", "fedprox": "#f47230", "fednova": "#00b894", "fedbn": "#f2a600"}
MARCADORES = {"fedavg": "o", "fedprox": "s", "fednova": "D", "fedbn": "^"}
CINZA = "#6b6b6b"
TEXTO = "#1f1f1f"
GRADE = "#e6e6e6"

B = 10000          # reamostragens bootstrap
PERMUTACOES = 10000
SEMENTE = 2027

LINHA_TESTE = re.compile(
    r"teste (?:c\d+ )?(\d+)/(\d+): arquivo=(\S+), anotadas=(\d+), predicoes>=([\d.]+)=(\d+), "
    r"acertos\(IoU ([\d.]+)\)=(\d+)"
)
LINHA_CLIENTE = re.compile(r"fl/dados > cliente (\d+): laminas=\[([^\]]*)\]")


# ----------------------------------------------------------------- leitura
def runs(exp):
    """Pastas de resultado de um metodo, uma por semente."""
    if exp == "central":
        return sorted((RAIZ / "centralizado/sementes/outputs").glob("seed_*")) or [CENTRAL]
    return sorted((RAIZ / "federado" / exp / "outputs").glob("seed_*"))


def por_imagem(run):
    """(nome, lamina, anotadas, predicoes, acertos) das imagens de teste."""
    linhas = []
    for texto in (run / "output.txt").read_text(errors="replace").splitlines():
        m = LINHA_TESTE.search(texto)
        if m:
            nome = m.group(3)
            lamina = re.match(r"(S\d+)", nome)
            linhas.append((nome, lamina.group(1) if lamina else "?",
                           int(m.group(4)), int(m.group(6)), int(m.group(8))))
    if len(linhas) != 40:
        raise SystemExit(f"{run}: esperava 40 imagens de teste, achei {len(linhas)}")
    return sorted(linhas)


def metricas_teste(run):
    caminho = run / "test_metrics.json"
    if not caminho.exists():
        caminho = run / "optuna/test_metrics.json"
    return json.loads(caminho.read_text())["metricas"]


def ms(valores):
    """Media e desvio padrao amostral (nan com um valor so)."""
    v = np.asarray(valores, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def ler_csv(caminho):
    with open(caminho, newline="") as f:
        return list(csv.DictReader(f))


def curva(exp, chave):
    """Rodadas e matriz (sementes, rodadas) da metrica de validacao."""
    eixo = "epoch" if exp == "central" else "rodada"
    xs, ys = None, []
    for run in runs(exp):
        linhas = [l for l in ler_csv(run / "results.csv") if l.get(chave)]
        x = [int(l[eixo]) for l in linhas]
        assert xs is None or x == xs, run
        xs = x
        ys.append([float(l[chave]) for l in linhas])
    return np.array(xs), np.array(ys)


def donos_das_laminas():
    donos = {}
    for texto in (runs("fedavg")[0] / "output.txt").read_text(errors="replace").splitlines():
        m = LINHA_CLIENTE.search(texto)
        if m:
            for lam in re.findall(r"'(S\d+)'", m.group(2)):
                donos[lam] = int(m.group(1))
    return donos


# ------------------------------------------------------------- estatistica
def prf(anot, pred, acer):
    p = acer / pred if pred else 0.0
    r = acer / anot if anot else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def matriz(por_run):
    """(sementes, imagens, 3): anotadas, predicoes e acertos."""
    return np.array([[l[2:] for l in linhas] for linhas in por_run], dtype=np.float64)


def prf_vetorizado(somas):
    a, p, h = somas[..., 0], somas[..., 1], somas[..., 2]
    prec = np.divide(h, p, out=np.zeros_like(h), where=p > 0)
    rec = np.divide(h, a, out=np.zeros_like(h), where=a > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(h), where=prec + rec > 0)
    return np.stack([prec, rec, f1], axis=-1)


def reamostrar(m, imgs, rng):
    """F1/P/R medios sobre sementes, reamostrando sementes e imagens (imgs: B x n)."""
    s = rng.integers(0, len(m), size=(B, len(m)))
    # somas[b, k] = contagens da semente s[b, k] nas imagens imgs[b]
    somas = m[s[:, :, None], imgs[:, None, :]].sum(axis=2)
    return prf_vetorizado(somas).mean(axis=1)


def bootstrap_ic(m, rng):
    imgs = rng.integers(0, m.shape[1], size=(B, m.shape[1]))
    return np.percentile(reamostrar(m, imgs, rng), [2.5, 97.5], axis=0)  # (2, 3)


def f1_medio(m):
    return prf_vetorizado(m.sum(axis=-2))[..., 2].mean(axis=-1)


def teste_pareado(ma, mb, rng):
    """Diferenca do F1 medio (a - b).

    IC: bootstrap das imagens (as mesmas para os dois) e das sementes de cada um.
    p_img: permutacao por imagem, trocando o bloco inteiro de sementes; exige o
    mesmo numero de sementes, entao com runs diferentes troca as contagens
    medias por semente (so ocorre com o centralizado de semente unica).
    p_sem: permutacao exata dos rotulos das sementes (nan com semente unica).
    """
    obs = f1_medio(ma) - f1_medio(mb)
    n = ma.shape[1]
    imgs = rng.integers(0, n, size=(B, n))
    dif = reamostrar(ma, imgs, rng)[:, 2] - reamostrar(mb, imgs, rng)[:, 2]
    ic = np.percentile(dif, [2.5, 97.5])

    xa, xb = (ma, mb) if len(ma) == len(mb) else (ma.mean(0, keepdims=True), mb.mean(0, keepdims=True))
    ref = f1_medio(xa) - f1_medio(xb)
    troca = (rng.random((PERMUTACOES, n)) < 0.5)[:, None, :, None]
    perm = np.concatenate([
        f1_medio(np.where(t, xb, xa)) - f1_medio(np.where(t, xa, xb))
        for t in np.array_split(troca, 20)])
    p_img = (np.sum(np.abs(perm) >= abs(ref) - 1e-12) + 1) / (PERMUTACOES + 1)

    p_sem = float("nan")
    if len(ma) > 1 and len(mb) > 1:
        f = np.concatenate([prf_vetorizado(m.sum(1))[:, 2] for m in (ma, mb)])
        difs = []
        for grupo in combinations(range(len(f)), len(ma)):
            dentro = np.isin(np.arange(len(f)), grupo)
            difs.append(f[dentro].mean() - f[~dentro].mean())
        p_sem = float(np.mean(np.abs(difs) >= abs(obs) - 1e-12))
    return obs, ic, p_img, p_sem


def holm(ps):
    ordem = np.argsort(ps)
    ajust = np.empty(len(ps))
    acumulado = 0.0
    for k, i in enumerate(ordem):
        acumulado = max(acumulado, min(1.0, (len(ps) - k) * ps[i]))
        ajust[i] = acumulado
    return ajust


# ---------------------------------------------------------------- figuras
def estilo(plt):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": CINZA, "axes.labelcolor": TEXTO, "xtick.color": CINZA,
        "ytick.color": CINZA, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
        "savefig.dpi": 300, "pdf.fonttype": 42,
    })


def salvar(fig, figuras, nome):
    for ext in ("pdf", "png"):
        fig.savefig(figuras / f"{nome}.{ext}", bbox_inches="tight")


def fig_curvas(plt, figuras):
    """(a) AP de validacao por rodada; (b) gap para o centralizado na mesma epoca."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 3.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.6, 1]})
    xc, yc = curva("central", "val_AP_VOC")
    yc = yc.mean(axis=0)
    a.plot(xc, yc, color=CINZA, lw=1.2, ls="--", label="Centralized", zorder=3)
    for e in ESTRATEGIAS:
        if not runs(e):
            continue
        x, ys = curva(e, "val_AP_VOC")
        y, dp = ys.mean(axis=0), ys.std(axis=0, ddof=1)
        a.fill_between(x, y - dp, y + dp, color=CORES[e], alpha=0.18, lw=0)
        a.plot(x, y, color=CORES[e], lw=1.2, marker=MARCADORES[e], ms=2.6,
               markevery=3, label=NOMES[e])
        comum = np.intersect1d(x, xc)
        gap = y[np.isin(x, comum)] - yc[np.isin(xc, comum)]
        b.plot(comum, gap, color=CORES[e], lw=1.2, marker=MARCADORES[e], ms=2.6, markevery=3)
    a.set_ylabel(r"Validation AP$_{0.1}$")
    a.set_ylim(0.2, 1.0)
    a.legend(loc="lower right", frameon=False, ncol=1)
    b.axhline(0, color=CINZA, lw=0.8)
    b.set_ylabel(r"Gap to centralized")
    b.set_xlabel("Round (federated) / epoch (centralized)")
    b.set_xlim(0.5, 30.5)
    fig.align_ylabels()
    salvar(fig, figuras, "curves_ap_round")
    plt.close(fig)


DETECTORES = ["RetinaNet", "Faster R-CNN", "EfficientDet-D0"]
COR_DETECTOR = {"RetinaNet": "#257de0", "Faster R-CNN": "#f47230", "EfficientDet-D0": "#00b894"}


def ler_outros():
    """Faster R-CNN e EfficientDet-D0 (tabela dos colegas; P/R/F1 em IoU 0,1)."""
    linhas = ler_csv(Path(__file__).resolve().parent / "artigo/outros_detectores.csv")
    for linha in linhas:
        for chave, valor in linha.items():
            if chave not in ("modelo", "metodo"):
                linha[chave] = float(valor)
    return linhas


def fig_pareto(plt, figuras, custos, testes, outros, feitas):
    """AP50 de teste x comunicacao total (log), todos os detectores e estrategias."""
    pontos = [("RetinaNet", e, custos[e]["comunicacao_gb"], testes[e]["AP50"][0]) for e in feitas]
    pontos += [(o["modelo"], o["metodo"], o["comunicacao_gb"], o["ap50"]) for o in outros]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ap_c = testes["central"]["AP50"][0]
    ax.axhline(ap_c, color=COR_DETECTOR["RetinaNet"], lw=0.9, ls="--", zorder=1)
    ax.text(4.4, ap_c + 0.002, "RetinaNet, centralized", color=TEXTO, fontsize=6.5, va="bottom")
    for modelo, metodo, x, y in pontos:
        ax.scatter([x], [y], s=26, color=COR_DETECTOR[modelo], marker=MARCADORES[metodo],
                   edgecolor="white", linewidth=0.8, zorder=3)
    for e in feitas:   # desvio entre sementes (os outros detectores tem um run so)
        ax.errorbar([custos[e]["comunicacao_gb"]], [testes[e]["AP50"][0]],
                    yerr=[testes[e]["AP50"][1]], color=COR_DETECTOR["RetinaNet"],
                    lw=0.8, zorder=2)
    fronteira, melhor = [], -1.0
    for modelo, metodo, x, y in sorted(pontos, key=lambda p: (p[2], -p[3])):
        if y > melhor:
            fronteira.append((x, y))
            melhor = y
    ax.plot(*zip(*fronteira), color=CINZA, lw=0.8, zorder=2)
    for modelo in DETECTORES:
        xs = [x for m, _, x, _ in pontos if m == modelo]
        ys = [y for m, _, _, y in pontos if m == modelo]
        ax.annotate(modelo, (np_media(xs), min(ys)), xytext=(0, -16 if modelo == "RetinaNet" else -9), textcoords="offset points",
                    ha="center", va="top", fontsize=7, color=TEXTO)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.set_xticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlim(4, 140)
    ax.set_ylim(0.64, 0.76)
    ax.set_xlabel("Total communication (GB, log scale)")
    ax.set_ylabel(r"Test AP$_{0.5}$")
    from matplotlib.lines import Line2D
    alcas = [Line2D([], [], color=CINZA, marker=MARCADORES[e], ls="", ms=4.5, label=NOMES[e])
             for e in ESTRATEGIAS]
    ax.legend(handles=alcas, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4,
              frameon=False, handletextpad=0.2, columnspacing=0.9)
    salvar(fig, figuras, "pareto_ap50_comm")
    plt.close(fig)


def np_media(valores):
    return float(np.exp(np.mean(np.log(valores))))


def tabela_detectores(testes, custos, outros, feitas):
    """Todos os detectores: desempenho (IoU 0,1 e AP50) e custo do treino federado."""
    chaves = ("PRECISION", "RECALL", "F1", "AP50")
    corpo = []
    for modelo in DETECTORES:
        do_modelo = {}
        if modelo == "RetinaNet":
            for e in feitas:
                c = custos[e]
                do_modelo[e] = ([testes[e][k] for k in chaves],
                                [c["treino_cr_s"], c["vram_mib"] / 1024,
                                 c["energia_gpu_wh"] * 3600 / 1e6, c["comunicacao_gb"], c["rodadas"]])
        for o in outros:
            if o["modelo"] == modelo:
                do_modelo[o["metodo"]] = (
                    [(o[k], float("nan")) for k in ("precision", "recall", "f1", "ap50")],
                    [o["treino_cliente_rodada_s"], o["pico_gpu_gib"], o["energia_mj"],
                     o["comunicacao_gb"], o["rodadas"]])
        melhor = {i: max(d[0][i][0] for d in do_modelo.values()) for i in (2, 3)}
        rodadas = int(next(iter(do_modelo.values()))[1][4])
        nome = modelo.replace("EfficientDet-D0", "EffDet-D0")
        nota = f"{rodadas} rounds, " + ("5 seeds" if modelo == "RetinaNet" else "1 seed")
        corpo.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{nome}}} ({nota})}} \\")
        if modelo == "RetinaNet":
            unico = r"$^\dagger$" if len(runs("central")) == 1 else ""
            corpo.append(rf"\quad Centralized{unico} & " +
                         " & ".join(cel(testes["central"][k]) for k in chaves) +
                         r" & -- & -- & -- & -- & -- \\")
        else:
            corpo.append(f"% TODO: baseline centralizado do {modelo} (os colegas vao mandar)")
            corpo.append(r"\quad Centralized & -- & -- & -- & -- & -- & -- & -- & -- & -- \\")
        for e in ESTRATEGIAS:
            if e not in do_modelo:
                corpo.append(f"% TODO: {NOMES[e]} do {modelo} ainda sem as sementes")
                corpo.append(rf"\quad {NOMES[e]} & " + " & ".join(["--"] * 9) + r" \\")
                continue
            des, (treino, gpu, energia, com, rod) = do_modelo[e]
            cels = [cel(v, i in melhor and v[0] >= melhor[i] - 1e-9) for i, v in enumerate(des)]
            corpo.append(f"\\quad {NOMES[e]} & " + " & ".join(cels) +
                         f" & {treino:.1f} & {gpu:.2f} & {energia:.2f} & {com:.2f} & {com / rod:.2f} \\\\")
        corpo.append(r"\midrule")
    corpo.pop()
    unico = (r" $^\dagger$Single run (seed 42)." if len(runs("central")) == 1 else "")
    return "\n".join([
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Test performance and cost of the three detectors (5 clients, slide-based "
        r"partition, 1 local epoch per round). RetinaNet: mean $\pm$ standard deviation over five "
        r"training seeds on a fixed split. Precision, recall and F1 at score threshold 0.5 "
        r"and IoU 0.1; AP$_{0.5}$ is all-point average precision at IoU 0.5. Train: mean client "
        r"training time per round. GPU: peak client memory. Energy: total GPU energy of client "
        r"training. Comm.: total download and upload of fp32 weights, also per round. Best "
        r"federated F1 and AP$_{0.5}$ of each detector in bold." + unico + "}",
        r"\label{tab:detectors}", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lccccccccc}", r"\toprule",
        r" & & & & & Train & GPU & Energy & Comm. & Comm./rd \\",
        r"Method & Prec. & Recall & F1 & AP$_{0.5}$ & (s) & (GiB) & (MJ) & (GB) & (GB) \\",
        r"\midrule", *corpo, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


# ----------------------------------------------------------------- tabelas
def f3(v):
    return f"{v:.3f}"


def cel(media_dp, negrito=False):
    m, d = media_dp
    txt = rf"\textbf{{{f3(m)}}}" if negrito else f3(m)
    return txt if np.isnan(d) else txt + rf"\,{{\scriptsize$\pm${f3(d)[1:]}}}"


def escrever(caminho, texto):
    caminho.write_text(texto)
    print(f"  {caminho}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figuras", type=Path, required=True)
    ap.add_argument("--tabelas", type=Path, required=True)
    ap.add_argument("--dados", type=Path, required=True)
    args = ap.parse_args()
    for p in (args.figuras, args.tabelas, args.dados):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEMENTE)
    feitas = [e for e in ESTRATEGIAS if runs(e)]
    exps = ["central"] + feitas
    for e in ["central"] + ESTRATEGIAS:
        print(f"{NOMES[e]}: {len(runs(e))} run(s)" + ("" if runs(e) else " -> FORA das tabelas"))

    imagens = {e: [por_imagem(r) for r in runs(e)] for e in exps}
    ref = [(l[0], l[2]) for l in imagens["central"][0]]
    for e in exps:
        for linhas in imagens[e]:
            assert [(l[0], l[2]) for l in linhas] == ref, e   # mesmas imagens e anotacoes
    mats = {e: matriz(imagens[e]) for e in exps}
    brutos = {e: [metricas_teste(r) for r in runs(e)] for e in exps}

    # conferencia: o micro-F1 recalculado do log bate com o test_metrics.json
    for e in exps:
        for m, t in zip(mats[e], brutos[e]):
            assert abs(prf(*m.sum(0))[2] - t["F1"]) < 1e-6, (e, t["F1"])
    testes = {e: {k: ms([t[k] for t in brutos[e]])
                  for k in ("PRECISION", "RECALL", "F1", "AP_VOC", "AP_TESE", "AP50")} for e in exps}

    # ---- Bloco A/B: desempenho no teste com IC bootstrap (sementes e imagens)
    ics = {e: bootstrap_ic(mats[e], rng) for e in exps}
    linhas_a = []
    for e in exps:
        t, (lo, hi) = testes[e], ics[e]
        linhas_a.append({
            "metodo": NOMES[e], "sementes": len(runs(e)),
            **{f"{n}{suf}": t[k][i] for n, k in
               (("precision", "PRECISION"), ("recall", "RECALL"), ("f1", "F1"), ("ap01", "AP_VOC"),
                ("ap_tese", "AP_TESE"), ("ap50", "AP50")) for i, suf in enumerate(("", "_dp"))},
            "f1_ic_lo": lo[2], "f1_ic_hi": hi[2], "recall_ic_lo": lo[1], "recall_ic_hi": hi[1],
        })
    linhas_s = [{"metodo": NOMES[e], "run": r.name if r != CENTRAL else "optunaFocalF1 (42)",
                 **{k.lower(): v for k, v in t.items()}}
                for e in exps for r, t in zip(runs(e), brutos[e])]

    # ---- testes pareados: cada estrategia x centralizado, e x FedAvg
    pares = [(e, "central") for e in feitas] + [(e, "fedavg") for e in feitas if e != "fedavg"]
    res = [(a_, b_, *teste_pareado(mats[a_], mats[b_], rng)) for a_, b_ in pares]
    # Holm sobre o maior dos dois p: so conta como efeito o que resiste a trocar
    # as imagens E as sementes.
    p_max = [np.nanmax([r[4], r[5]]) for r in res]
    corte = len(feitas)
    p_holm = np.concatenate([holm(p_max[:corte]), holm(p_max[corte:])])
    linhas_t = [{"a": NOMES[a_], "b": NOMES[b_], "delta_f1": d, "ic_lo": ic[0], "ic_hi": ic[1],
                 "p_img": pi, "p_sem": ps, "p_holm": ph}
                for (a_, b_, d, ic, pi, ps), ph in zip(res, p_holm)]

    # ---- Bloco C: custos (media entre sementes)
    custos = {}
    for e in feitas:
        rs = [json.loads((r / "tracker/resumo.json").read_text()) for r in runs(e)]
        media = lambda f: ms([f(r) for r in rs])[0]
        custos[e] = {
            "mb_envio": media(lambda r: r["mb_por_envio"]),
            "comunicacao_gb": media(lambda r: r["comunicacao_total_gb"]),
            "duracao_h": media(lambda r: r["duracao_total_s"] / 3600),
            "treino_clientes_h": media(lambda r: r["tempo_treino_clientes_total_s"] / 3600),
            "energia_gpu_wh": media(lambda r: r["energia_gpu_clientes_total_wh"]),
            "vram_mib": media(lambda r: r["pico_vram_cliente_mib"]),
            "agreg_medio_s": media(lambda r: r["tempo_agregacao_medio_s"]),
            "agreg_n5_s": media(lambda r: r["escalabilidade"]["5"]),
            "agreg_n10_s": media(lambda r: r["escalabilidade"]["10"]),
            "treino_cr_s": media(lambda r: r["tempo_treino_cliente_rodada_medio_s"]),
            "treino_cr_s_dp": ms([r["tempo_treino_cliente_rodada_medio_s"] for r in rs])[1],
            "energia_gpu_wh_dp": ms([r["energia_gpu_clientes_total_wh"] for r in rs])[1],
            "rodadas": rs[0]["rodadas"],
        }

    outros = ler_outros()

    # ---- Bloco D (sensibilidade por lamina)
    donos = donos_das_laminas()
    base = imagens["central"][0]
    laminas = sorted({l[1] for l in base}, key=lambda s: int(s[1:]))
    contagem = {lam: (sum(l[1] == lam for l in base), sum(l[2] for l in base if l[1] == lam))
                for lam in laminas}
    rec = {}   # rec[metodo] = matriz (sementes, laminas)
    for e in exps:
        rec[e] = np.array([[sum(l[4] for l in linhas if l[1] == lam) / contagem[lam][1]
                            for lam in laminas] for linhas in imagens[e]])
    # amplitude por semente e depois media: comparavel entre 1 e 5 sementes
    amplitude = {e: float((rec[e].max(1) - rec[e].min(1)).mean()) for e in exps}

    # ---- DP v1 (epsilon = 8)
    dp = {}
    for e in ESTRATEGIAS:
        base = RAIZ / "federado" / f"{e}_dp/outputs/v1-2026-12-10"
        m = json.loads((base / "test_metrics.json").read_text())["metricas"]
        r = json.loads((base / "tracker/resumo.json").read_text())
        dp[e] = {"f1": m["F1"], "ap01": m["AP_VOC"], "recall": m["RECALL"],
                 "precision": m["PRECISION"], "melhor_rodada": m["MELHOR_RODADA"],
                 "epsilon": 8.0}

    # ---------------- CSVs
    def csv_out(nome, linhas):
        with open(args.dados / nome, "w", newline="") as f:
            campos = list(dict.fromkeys(k for l in linhas for k in l))
            w = csv.DictWriter(f, fieldnames=campos, restval="")
            w.writeheader()
            w.writerows(linhas)
        print(f"  {args.dados / nome}")

    print("dados:")
    csv_out("teste_ic.csv", linhas_a)
    csv_out("teste_por_semente.csv", linhas_s)
    csv_out("testes_pareados.csv", linhas_t)
    csv_out("custos.csv", [{"metodo": NOMES[e], **custos[e]} for e in feitas])
    csv_out("recall_por_lamina.csv", [
        {"lamina": lam, "cliente": donos.get(lam, ""), "imagens": contagem[lam][0],
         "bacilos": contagem[lam][1],
         **{f"{NOMES[e]}{suf}": ms(rec[e][:, i])[j] for e in exps for j, suf in enumerate(("", "_dp"))}}
        for i, lam in enumerate(laminas)])
    csv_out("dp_v1.csv", [{"metodo": NOMES[e], **dp[e]} for e in ESTRATEGIAS])
    csv_out("por_imagem.csv", [
        {"metodo": NOMES[e], "run": r.name if r != CENTRAL else "42", "imagem": l[0], "lamina": l[1], "anotadas": l[2],
         "predicoes": l[3], "acertos": l[4]} for e in exps
        for r, linhas in zip(runs(e), imagens[e]) for l in linhas])

    # ---------------- tabelas LaTeX
    print("tabelas:")
    escrever(args.tabelas / "detectors.tex", tabela_detectores(testes, custos, outros, feitas))

    curto = {"Centralized": "Cent."}
    def pv(p):
        return "--" if np.isnan(p) else (r"$<$0.001" if p < 0.001 else f3(p))
    corpo = [f"{lt['a']} vs.\\ {curto.get(lt['b'], lt['b'])} & {lt['delta_f1']:+.3f} & "
             f"[{lt['ic_lo']:+.3f}, {lt['ic_hi']:+.3f}] & {pv(lt['p_img'])} & {pv(lt['p_sem'])} & "
             f"{pv(lt['p_holm'])} \\\\" for lt in linhas_t]
    nota = (" The centralized model has a single run, so its comparisons do not cover its "
            "own seed variability." if len(runs("central")) == 1 else "")
    escrever(args.tabelas / "paired_tests.tex", "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{RetinaNet: differences in mean test F1. CI: 95\% bootstrap over test images "
        r"and training seeds. $p_{\mathrm{img}}$: paired permutation of the two methods within "
        r"each of the 40 images; $p_{\mathrm{seed}}$: exact permutation of the seed labels; "
        r"$p_{\mathrm{H}}$: Holm correction, within each family, of the larger of the two." + nota + "}",
        r"\label{tab:paired-tests}", r"\footnotesize", r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r"Comparison & $\Delta$F1 & 95\% CI & $p_{\mathrm{img}}$ & $p_{\mathrm{seed}}$ & "
        r"$p_{\mathrm{H}}$ \\", r"\midrule",
        *corpo[:corte], r"\midrule", *corpo[corte:], r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))

    corpo = []
    for i, lam in enumerate(laminas):
        vals = {e: rec[e][:, i].mean() for e in exps}
        melhor = max(vals.values())
        cels = ["--" if e not in vals else
                f"\\textbf{{{f3(vals[e])}}}" if abs(vals[e] - melhor) < 1e-12 else f3(vals[e])
                for e in ["central"] + ESTRATEGIAS]
        corpo.append(f"{lam} & {donos.get(lam, '--')} & {contagem[lam][0]} & {contagem[lam][1]} & "
                     + " & ".join(cels) + r" \\")
    nota = " Centralized: single run." if len(runs("central")) == 1 else ""
    escrever(args.tabelas / "recall_per_slide.tex", "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{RetinaNet test recall (sensitivity) per slide at score threshold 0.5, mean over "
        r"five seeds. Cl.: federated client that owns the slide's training images; Img./Bac.: test "
        r"images and annotated bacilli; Avg/Prox/Nova/BN: Fed* algorithms. Last row: range "
        r"(max$-$min) across slides, computed per seed and averaged." + nota + "}",
        r"\label{tab:recall-slide}", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{lcccccccc}", r"\toprule",
        r"Slide & Cl. & Img. & Bac. & Cent. & Avg & Prox & Nova & BN \\",
        r"\midrule", *corpo, r"\midrule",
        r"Range & & & & " + " & ".join(f3(amplitude[e]) if e in exps else "--"
                                       for e in ["central"] + ESTRATEGIAS) + r" \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))

    corpo = [f"{NOMES[e]} & {f3(dp[e]['precision'])} & {f3(dp[e]['recall'])} & "
             f"{f3(dp[e]['f1'])} & {f3(dp[e]['ap01'])} & {int(dp[e]['melhor_rodada'])} \\\\"
             for e in ESTRATEGIAS]
    escrever(args.tabelas / "dp.tex", "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Federated RetinaNet trained with DP-SGD ($\varepsilon=8$, $\delta=10^{-3}$, "
        r"per-sample clipping $C=1$). Best round chosen on validation.}",
        r"\label{tab:dp}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Strategy & Prec. & Recall & F1 & AP$_{0.1}$ & Round \\", r"\midrule",
        *corpo, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))

    # ---------------- figuras
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    estilo(plt)
    print("figuras:")
    fig_curvas(plt, args.figuras)
    fig_pareto(plt, args.figuras, custos, testes, outros, feitas)
    for nome in ("curves_ap_round", "pareto_ap50_comm"):
        print(f"  {args.figuras / nome}.pdf")

    # ---------------- resumo no terminal
    print("\nteste (media ± dp; F1 com IC 95% sobre sementes e imagens):")
    for la in linhas_a:
        print(f"  {la['metodo']:12s} F1={la['f1']:.4f}±{la['f1_dp']:.4f} "
              f"[{la['f1_ic_lo']:.4f}, {la['f1_ic_hi']:.4f}] P={la['precision']:.4f} R={la['recall']:.4f} "
              f"AP01={la['ap01']:.4f} AP50={la['ap50']:.4f}±{la['ap50_dp']:.4f}")
    print("pareados:")
    for lt in linhas_t:
        print(f"  {lt['a']:8s} vs {lt['b']:12s} dF1={lt['delta_f1']:+.4f} "
              f"[{lt['ic_lo']:+.4f}, {lt['ic_hi']:+.4f}] p_img={lt['p_img']:.4f} "
              f"p_sem={lt['p_sem']:.4f} holm={lt['p_holm']:.4f}")
    print("recall por lamina (media [min, max] entre sementes):")
    for i, lam in enumerate(laminas):
        print(f"  {lam} (cliente {donos.get(lam, '-')}, {contagem[lam][0]} img, {contagem[lam][1]} bac): " +
              " ".join(f"{NOMES[e]}={rec[e][:, i].mean():.3f}[{rec[e][:, i].min():.3f},{rec[e][:, i].max():.3f}]"
                       for e in exps))
    print("amplitude:", {NOMES[e]: round(v, 3) for e, v in amplitude.items()})
    # convergencia: gap de AP_0.1 na validacao
    xc, yc = curva("central", "val_AP_VOC")
    yc = yc.mean(0)
    print(f"validacao central: ep1={yc[0]:.3f} ep2={yc[1]:.3f} max={yc.max():.3f} (ep {xc[yc.argmax()]})")
    for e in feitas:
        x, ys = curva(e, "val_AP_VOC")
        y = ys.mean(0)
        gap = y - yc[np.isin(xc, x)]
        print(f"  {NOMES[e]}: r1={y[0]:.3f} 90%_central_na_rodada={[int(x[np.argmax(l >= 0.9 * yc.max())]) for l in ys]} "
              f"gap10+=[{gap[9:].min():+.3f}, {gap[9:].max():+.3f}] gap_ult10={gap[-10:].mean():+.4f} "
              f"por_semente={np.round((ys - yc)[:, -10:].mean(1), 3).tolist()}")
    print("custos:", json.dumps(custos, indent=1))
    print("dp:", json.dumps(dp, indent=1))


if __name__ == "__main__":
    main()
