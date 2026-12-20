"""Tabelas, figuras e testes estatisticos da secao Results do artigo (RetinaNet).

Le apenas o que ja esta no repositorio:
  - centralizado/optunaFocalF1/outputs/{results.csv,output.txt,optuna/test_metrics.json}
  - federado/<estrategia>/outputs/piloto-2026-12-07/{results.csv,output.txt,test_metrics.json,tracker/}
  - federado/<estrategia>_dp/outputs/v1-2026-12-10/ (DP-SGD, epsilon = 8)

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
from datetime import datetime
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
PILOTO = "piloto-2026-12-07"   # runs de semente unica (42), antes das repeticoes


def pasta(exp):
    return CENTRAL if exp == "central" else RAIZ / "federado" / exp / "outputs" / PILOTO


def por_imagem(exp):
    """(nome, lamina, anotadas, predicoes, acertos) das imagens de teste."""
    linhas = []
    for texto in (pasta(exp) / "output.txt").read_text(errors="replace").splitlines():
        m = LINHA_TESTE.search(texto)
        if m:
            nome = m.group(3)
            lamina = re.match(r"(S\d+)", nome)
            linhas.append((nome, lamina.group(1) if lamina else "?",
                           int(m.group(4)), int(m.group(6)), int(m.group(8))))
    if len(linhas) != 40:
        raise SystemExit(f"{exp}: esperava 40 imagens de teste, achei {len(linhas)}")
    return linhas


def metricas_teste(exp):
    if exp == "central":
        return json.loads((CENTRAL / "optuna/test_metrics.json").read_text())["metricas"]
    return json.loads((pasta(exp) / "test_metrics.json").read_text())["metricas"]


def ler_csv(caminho):
    with open(caminho, newline="") as f:
        return list(csv.DictReader(f))


def curva(exp, chave):
    linhas = ler_csv(pasta(exp) / "results.csv")
    eixo = "epoch" if exp == "central" else "rodada"
    xs, ys = [], []
    for linha in linhas:
        if linha.get(chave):
            xs.append(int(linha[eixo]))
            ys.append(float(linha[chave]))
    return np.array(xs), np.array(ys)


def donos_das_laminas():
    donos = {}
    for texto in (pasta("fedavg") / "output.txt").read_text(errors="replace").splitlines():
        m = LINHA_CLIENTE.search(texto)
        if m:
            for lam in re.findall(r"'(S\d+)'", m.group(2)):
                donos[lam] = int(m.group(1))
    return donos


def duracao_central_h():
    linhas = ler_csv(CENTRAL / "results.csv")
    t = [datetime.strptime(l["timestamp"], "%Y-%m-%d %H:%M:%S") for l in linhas]
    # a primeira linha e gravada ao fim da epoca 1: soma a duracao media de uma epoca
    total = (t[-1] - t[0]).total_seconds() * len(t) / (len(t) - 1)
    return total / 3600


# ------------------------------------------------------------- estatistica
def prf(anot, pred, acer):
    p = acer / pred if pred else 0.0
    r = acer / anot if anot else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def matriz(linhas):
    return np.array([[a, p, h] for _, _, a, p, h in linhas], dtype=np.float64)


def prf_vetorizado(somas):
    a, p, h = somas[..., 0], somas[..., 1], somas[..., 2]
    prec = np.divide(h, p, out=np.zeros_like(h), where=p > 0)
    rec = np.divide(h, a, out=np.zeros_like(h), where=a > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(h), where=prec + rec > 0)
    return np.stack([prec, rec, f1], axis=-1)


def bootstrap_ic(m, rng):
    idx = rng.integers(0, len(m), size=(B, len(m)))
    est = prf_vetorizado(m[idx].sum(axis=1))
    return np.percentile(est, [2.5, 97.5], axis=0)  # (2, 3)


def teste_pareado(ma, mb, rng):
    """Diferenca de F1 (a - b) pareada por imagem: IC bootstrap e permutacao."""
    obs = prf_vetorizado(ma.sum(0))[2] - prf_vetorizado(mb.sum(0))[2]
    idx = rng.integers(0, len(ma), size=(B, len(ma)))
    dif = prf_vetorizado(ma[idx].sum(1))[:, 2] - prf_vetorizado(mb[idx].sum(1))[:, 2]
    ic = np.percentile(dif, [2.5, 97.5])
    troca = rng.random((PERMUTACOES, len(ma))) < 0.5
    pa = np.where(troca[..., None], mb[None], ma[None]).sum(1)
    pb = np.where(troca[..., None], ma[None], mb[None]).sum(1)
    perm = prf_vetorizado(pa)[:, 2] - prf_vetorizado(pb)[:, 2]
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (PERMUTACOES + 1)
    return obs, ic, p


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
    a.plot(xc, yc, color=CINZA, lw=1.2, ls="--", label="Centralized", zorder=3)
    for e in ESTRATEGIAS:
        x, y = curva(e, "val_AP_VOC")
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


def fig_pareto(plt, figuras, custos, testes, outros):
    """AP50 de teste x comunicacao total (log), todos os detectores e estrategias."""
    pontos = [("RetinaNet", e, custos[e]["comunicacao_gb"], testes[e]["AP50"]) for e in ESTRATEGIAS]
    pontos += [(o["modelo"], o["metodo"], o["comunicacao_gb"], o["ap50"]) for o in outros]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ap_c = testes["central"]["AP50"]
    ax.axhline(ap_c, color=COR_DETECTOR["RetinaNet"], lw=0.9, ls="--", zorder=1)
    ax.text(5.6, ap_c + 0.002, "RetinaNet, centralized", color=TEXTO, fontsize=6.5, va="bottom")
    for modelo, metodo, x, y in pontos:
        ax.scatter([x], [y], s=26, color=COR_DETECTOR[modelo], marker=MARCADORES[metodo],
                   edgecolor="white", linewidth=0.8, zorder=3)
    fronteira, melhor = [], -1.0
    for modelo, metodo, x, y in sorted(pontos, key=lambda p: (p[2], -p[3])):
        if y > melhor:
            fronteira.append((x, y))
            melhor = y
    ax.plot(*zip(*fronteira), color=CINZA, lw=0.8, zorder=2)
    for modelo in DETECTORES:
        xs = [x for m, _, x, _ in pontos if m == modelo]
        ys = [y for m, _, _, y in pontos if m == modelo]
        ax.annotate(modelo, (np_media(xs), min(ys)), xytext=(0, -9), textcoords="offset points",
                    ha="center", va="top", fontsize=7, color=TEXTO)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.set_xticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlim(5, 130)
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


def tabela_detectores(testes, custos, outros):
    """Todos os detectores: desempenho (IoU 0,1 e AP50) e custo do treino federado."""
    linhas = []
    for e in ESTRATEGIAS:
        t, c = testes[e], custos[e]
        linhas.append({"modelo": "RetinaNet", "metodo": e, "precision": t["PRECISION"],
                       "recall": t["RECALL"], "f1": t["F1"], "ap50": t["AP50"],
                       "treino_cliente_rodada_s": c["treino_cr_s"],
                       "pico_gpu_gib": c["vram_mib"] / 1024,
                       "energia_mj": c["energia_gpu_wh"] * 3600 / 1e6,
                       "comunicacao_gb": c["comunicacao_gb"], "rodadas": c["rodadas"]})
    linhas += outros
    centrais = {"RetinaNet": testes["central"]}
    corpo = []
    for modelo in DETECTORES:
        do_modelo = {l["metodo"]: l for l in linhas if l["modelo"] == modelo}
        melhor_f1 = max(l["f1"] for l in do_modelo.values())
        melhor_ap = max(l["ap50"] for l in do_modelo.values())
        rodadas = int(next(iter(do_modelo.values()))["rodadas"])
        nome = modelo.replace("EfficientDet-D0", "EffDet-D0")
        corpo.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{nome}}} ({rodadas} rounds)}} \\")
        cen = centrais.get(modelo)
        if cen:
            corpo.append(rf"\quad Centralized & {f3(cen['PRECISION'])} & {f3(cen['RECALL'])} & "
                         rf"{f3(cen['F1'])} & {f3(cen['AP50'])} & -- & -- & -- & -- & -- \\")
        else:
            corpo.append(f"% TODO: baseline centralizado do {modelo} (os colegas vao mandar)")
            corpo.append(r"\quad Centralized & -- & -- & -- & -- & -- & -- & -- & -- & -- \\")
        for e in ESTRATEGIAS:
            l = do_modelo[e]
            f1 = f3(l["f1"]) if l["f1"] < melhor_f1 - 1e-9 else rf"\textbf{{{f3(l['f1'])}}}"
            ap = f3(l["ap50"]) if l["ap50"] < melhor_ap - 1e-9 else rf"\textbf{{{f3(l['ap50'])}}}"
            corpo.append(
                f"\\quad {NOMES[e]} & {f3(l['precision'])} & {f3(l['recall'])} & {f1} & {ap} & "
                f"{l['treino_cliente_rodada_s']:.1f} & {l['pico_gpu_gib']:.2f} & "
                f"{l['energia_mj']:.2f} & {l['comunicacao_gb']:.2f} & "
                f"{l['comunicacao_gb'] / l['rodadas']:.2f} \\\\")
        corpo.append(r"\midrule")
    corpo.pop()
    return "\n".join([
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Test performance and cost of the three detectors (5 clients, slide-based "
        r"partition, 1 local epoch per round). Precision, recall and F1 at score threshold 0.5 "
        r"and IoU 0.1; AP$_{0.5}$ is all-point average precision at IoU 0.5. Train: mean client "
        r"training time per round. GPU: peak client memory. Energy: total GPU energy of client "
        r"training. Comm.: total download and upload of fp32 weights, also per round. Best "
        r"federated F1 and AP$_{0.5}$ of each detector in bold.}",
        r"\label{tab:detectors}", r"\small",
        r"\begin{tabular}{lccccccccc}", r"\toprule",
        r" & & & & & Train & GPU & Energy & Comm. & Comm./rd \\",
        r"Method & Prec. & Recall & F1 & AP$_{0.5}$ & (s) & (GiB) & (MJ) & (GB) & (GB) \\",
        r"\midrule", *corpo, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


# ----------------------------------------------------------------- tabelas
def f3(v):
    return f"{v:.3f}"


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
    exps = ["central"] + ESTRATEGIAS

    imagens = {e: por_imagem(e) for e in exps}
    nomes_ref = [l[0] for l in imagens["central"]]
    for e in exps:
        assert sorted(l[0] for l in imagens[e]) == sorted(nomes_ref), e
        imagens[e] = sorted(imagens[e], key=lambda l: nomes_ref.index(l[0]))
    mats = {e: matriz(imagens[e]) for e in exps}
    testes = {e: metricas_teste(e) for e in exps}

    # conferencia: o micro-F1 recalculado do log bate com o test_metrics.json
    for e in exps:
        p, r, f = prf(*mats[e].sum(0))
        assert abs(f - testes[e]["F1"]) < 1e-6, (e, f, testes[e]["F1"])

    # ---- Bloco A/B: desempenho no teste com IC bootstrap e gap
    ics = {e: bootstrap_ic(mats[e], rng) for e in exps}
    linhas_a = []
    for e in exps:
        t = testes[e]
        lo, hi = ics[e]
        linhas_a.append({
            "metodo": NOMES[e], "precision": t["PRECISION"], "recall": t["RECALL"],
            "f1": t["F1"], "f1_ic_lo": lo[2], "f1_ic_hi": hi[2],
            "recall_ic_lo": lo[1], "recall_ic_hi": hi[1],
            "ap01": t["AP_VOC"], "ap_tese": t["AP_TESE"], "ap50": t["AP50"],
            "melhor_rodada": t.get("MELHOR_RODADA", ""),
        })

    # ---- testes pareados: cada estrategia x centralizado, e x FedAvg
    pares = [(e, "central") for e in ESTRATEGIAS] + [(e, "fedavg") for e in ESTRATEGIAS[1:]]
    res = [(a_, b_, *teste_pareado(mats[a_], mats[b_], rng)) for a_, b_ in pares]
    p_holm = np.concatenate([holm([r[4] for r in res[:4]]), holm([r[4] for r in res[4:]])])
    linhas_t = [{"a": NOMES[a_], "b": NOMES[b_], "delta_f1": d, "ic_lo": ic[0], "ic_hi": ic[1],
                 "p_perm": p, "p_holm": ph}
                for (a_, b_, d, ic, p), ph in zip(res, p_holm)]

    # ---- Bloco C: custos
    custos = {}
    for e in ESTRATEGIAS:
        r = json.loads((pasta(e) / "tracker/resumo.json").read_text())
        custos[e] = {
            "mb_envio": r["mb_por_envio"], "comunicacao_gb": r["comunicacao_total_gb"],
            "duracao_h": r["duracao_total_s"] / 3600,
            "treino_clientes_h": r["tempo_treino_clientes_total_s"] / 3600,
            "energia_gpu_wh": r["energia_gpu_clientes_total_wh"],
            "vram_mib": r["pico_vram_cliente_mib"],
            "agreg_medio_s": r["tempo_agregacao_medio_s"],
            "agreg_n5_s": r["escalabilidade"]["5"], "agreg_n10_s": r["escalabilidade"]["10"],
            "treino_cr_s": r["tempo_treino_cliente_rodada_medio_s"],
            "rodadas": r["rodadas"],
        }
    custos["central"] = {"duracao_h": duracao_central_h()}

    outros = ler_outros()

    # ---- Bloco D (sensibilidade por lamina)
    donos = donos_das_laminas()
    laminas = sorted({l[1] for l in imagens["central"]}, key=lambda s: int(s[1:]))
    tab_lam = {}
    for lam in laminas:
        tab_lam[lam] = {}
        for e in exps:
            sel = [l for l in imagens[e] if l[1] == lam]
            a_, p_, h_ = (sum(l[i] for l in sel) for i in (2, 3, 4))
            tab_lam[lam][e] = (len(sel), prf(a_, p_, h_)[1], a_)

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
            w = csv.DictWriter(f, fieldnames=list(linhas[0]), restval="")
            w.writeheader()
            w.writerows(linhas)
        print(f"  {args.dados / nome}")

    print("dados:")
    csv_out("teste_ic.csv", linhas_a)
    csv_out("testes_pareados.csv", linhas_t)
    csv_out("custos.csv", [{"metodo": NOMES[e], **custos[e]} for e in ESTRATEGIAS + ["central"]])
    csv_out("recall_por_lamina.csv", [
        {"lamina": lam, "cliente": donos.get(lam, ""), "imagens": tab_lam[lam]["central"][0],
         "bacilos": tab_lam[lam]["central"][2],
         **{NOMES[e]: tab_lam[lam][e][1] for e in exps}} for lam in laminas])
    csv_out("dp_v1.csv", [{"metodo": NOMES[e], **dp[e]} for e in ESTRATEGIAS])
    csv_out("por_imagem.csv", [
        {"metodo": NOMES[e], "imagem": l[0], "lamina": l[1], "anotadas": l[2],
         "predicoes": l[3], "acertos": l[4]} for e in exps for l in imagens[e]])

    # ---------------- tabelas LaTeX
    print("tabelas:")
    escrever(args.tabelas / "detectors.tex", tabela_detectores(testes, custos, outros))

    curto = {"Centralized": "Cent."}
    corpo = [f"{lt['a']} vs.\\ {curto.get(lt['b'], lt['b'])} & {lt['delta_f1']:+.3f} & "
             f"[{lt['ic_lo']:+.3f}, {lt['ic_hi']:+.3f}] & {lt['p_perm']:.3f} & "
             f"{lt['p_holm']:.3f} \\\\" for lt in linhas_t]
    escrever(args.tabelas / "paired_tests.tex", "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Paired comparisons of test F1, resampling the 40 test images. "
        r"$p$: two-sided paired permutation test (10{,}000 permutations); "
        r"$p_{\mathrm{Holm}}$: Holm-corrected within each family.}",
        r"\label{tab:paired-tests}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"Comparison & $\Delta$F1 & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ \\", r"\midrule",
        *corpo[:4], r"\midrule", *corpo[4:], r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))

    corpo = []
    for lam in laminas:
        n, _, gt = tab_lam[lam]["central"]
        vals = [tab_lam[lam][e][1] for e in exps]
        melhor = max(vals)
        cel = [f"\\textbf{{{f3(v)}}}" if abs(v - melhor) < 1e-12 else f3(v) for v in vals]
        corpo.append(f"{lam} & {donos.get(lam, '--')} & {n} & {gt} & " + " & ".join(cel) + r" \\")
    amp = [max(tab_lam[l][e][1] for l in laminas) - min(tab_lam[l][e][1] for l in laminas)
           for e in exps]
    escrever(args.tabelas / "recall_per_slide.tex", "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Test recall (sensitivity) per slide at score threshold 0.5. Cl.: federated "
        r"client that owns the slide's training images; Img./Bac.: test images and annotated "
        r"bacilli; Avg/Prox/Nova/BN: Fed* algorithms. Last row: range (max$-$min) across slides.}",
        r"\label{tab:recall-slide}", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{lccc" + "c" * len(exps) + "}", r"\toprule",
        r"Slide & Cl. & Img. & Bac. & Cent. & Avg & Prox & Nova & BN \\",
        r"\midrule", *corpo, r"\midrule",
        r"Range & & & & " + " & ".join(f3(v) for v in amp) + r" \\",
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
    fig_pareto(plt, args.figuras, custos, testes, outros)
    for nome in ("curves_ap_round", "pareto_ap50_comm"):
        print(f"  {args.figuras / nome}.pdf")

    # ---------------- resumo no terminal
    print("\nteste (F1 [IC 95%], AP_0.1):")
    for la in linhas_a:
        print(f"  {la['metodo']:12s} F1={la['f1']:.4f} [{la['f1_ic_lo']:.4f}, {la['f1_ic_hi']:.4f}] "
              f"R={la['recall']:.4f} AP01={la['ap01']:.4f}")
    print("pareados:")
    for lt in linhas_t:
        print(f"  {lt['a']:8s} vs {lt['b']:12s} dF1={lt['delta_f1']:+.4f} "
              f"[{lt['ic_lo']:+.4f}, {lt['ic_hi']:+.4f}] p={lt['p_perm']:.4f} holm={lt['p_holm']:.4f}")
    print("recall por lamina:")
    for lam in laminas:
        print(f"  {lam} (cliente {donos.get(lam, '-')}, {tab_lam[lam]['central'][0]} img, "
              f"{tab_lam[lam]['central'][2]} bac): " +
              " ".join(f"{NOMES[e]}={tab_lam[lam][e][1]:.3f}" for e in exps))
    print("custos:", json.dumps(custos, indent=1))
    print("dp:", json.dumps(dp, indent=1))


if __name__ == "__main__":
    main()
