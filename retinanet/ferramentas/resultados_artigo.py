"""Tabelas, figuras e testes estatisticos da secao Results do artigo (RetinaNet).

Le apenas o que ja esta no repositorio:
  - centralizado/optunaFocalF1/outputs/{results.csv,output.txt,optuna/test_metrics.json}
  - federado/<estrategia>/outputs/{results.csv,output.txt,test_metrics.json,tracker/}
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
def pasta(exp):
    return CENTRAL if exp == "central" else RAIZ / "federado" / exp / "outputs"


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


def fig_pareto(plt, figuras, custos, testes):
    """AP de teste x tempo total de execucao (h); comunicacao e identica entre estrategias."""
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ap_c = testes["central"]["AP_VOC"]
    ax.axhline(ap_c, color=CINZA, lw=1.0, ls="--")
    ax.text(0.01, ap_c + 0.0004, "Centralized", transform=ax.get_yaxis_transform(),
            color=TEXTO, fontsize=7, va="bottom")
    pts = []
    for e in ESTRATEGIAS:
        x, y = custos[e]["duracao_h"], testes[e]["AP_VOC"]
        pts.append((x, y, e))
        ax.scatter([x], [y], s=28, color=CORES[e], marker=MARCADORES[e],
                   edgecolor="white", linewidth=1.0, zorder=3)
        dx, ha = (-5, "right") if e == "fedbn" else (5, "left")
        ax.annotate(NOMES[e], (x, y), xytext=(dx, -3), textcoords="offset points",
                    fontsize=7, color=TEXTO, ha=ha)
    fronteira, melhor = [], -1
    for x, y, e in sorted(pts):
        if y > melhor:
            fronteira.append((x, y))
            melhor = y
    ax.plot(*zip(*fronteira), color=CINZA, lw=0.8, zorder=2)
    ax.set_xlabel("Total wall-clock time (h)")
    ax.set_ylabel(r"Test AP$_{0.1}$")
    ax.margins(x=0.25, y=0.25)
    salvar(fig, figuras, "pareto_ap_time")
    plt.close(fig)


def fig_laminas(plt, figuras, tab_lam, laminas):
    """Recall por lamina: pontos deslocados (eixo y nao comeca em zero, entao nada de barras)."""
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    exps = ["central"] + ESTRATEGIAS
    passo = 0.14
    pos = np.arange(len(laminas))
    for k, e in enumerate(exps):
        vals = [tab_lam[l][e][1] for l in laminas]
        desloc = (k - (len(exps) - 1) / 2) * passo
        ax.scatter(pos + desloc, vals, s=16, color=CINZA if e == "central" else CORES[e],
                   marker="x" if e == "central" else MARCADORES[e], linewidth=1.0 if e == "central" else 0.6,
                   edgecolor=None if e == "central" else "white", label=NOMES[e], zorder=3)
    for x in pos[:-1] + 0.5:
        ax.axvline(x, color=GRADE, lw=0.6, zorder=1)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{l}\n({tab_lam[l]['central'][2]})" for l in laminas])
    ax.set_xlim(-0.5, len(laminas) - 0.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Test recall (sensitivity)")
    ax.set_xlabel("Slide (annotated bacilli in test)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=5, frameon=False,
              handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
    salvar(fig, figuras, "recall_per_slide")
    plt.close(fig)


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
        }
    custos["central"] = {"duracao_h": duracao_central_h()}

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
    ap_c, f1_c = testes["central"]["AP_VOC"], testes["central"]["F1"]
    corpo = []
    for e, la in zip(exps, linhas_a):
        dap = "--" if e == "central" else f"{la['ap01'] - ap_c:+.3f}"
        df1 = "--" if e == "central" else f"{la['f1'] - f1_c:+.3f}"
        corpo.append(
            f"{NOMES[e]} & {f3(la['precision'])} & {f3(la['recall'])} & "
            f"{f3(la['f1'])} {{\\scriptsize[{f3(la['f1_ic_lo'])}, {f3(la['f1_ic_hi'])}]}} & "
            f"{df1} & {f3(la['ap01'])} & {dap} & {f3(la['ap50'])} \\\\")
    escrever(args.tabelas / "test_performance.tex", "\n".join([
        r"\begin{table*}[t]", r"\centering",
        r"\caption{RetinaNet on the held-out test set (40 images, 614 bacilli). Precision, "
        r"recall and F1 at score threshold 0.5 and IoU 0.1; brackets give 95\% bootstrap "
        r"intervals over test images. $\Delta$ is the difference to the centralized baseline. "
        r"AP$_{0.1}$ and AP$_{0.5}$ are all-point average precision at IoU 0.1 and 0.5.}",
        r"\label{tab:test-performance}",
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r"Method & Precision & Recall & F1 [95\% CI] & $\Delta$F1 & AP$_{0.1}$ & "
        r"$\Delta$AP$_{0.1}$ & AP$_{0.5}$ \\", r"\midrule",
        corpo[0], r"\midrule", *corpo[1:], r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]))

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
    for e in ESTRATEGIAS:
        c = custos[e]
        corpo.append(
            f"{NOMES[e]} & {c['mb_envio']:.1f} & {c['comunicacao_gb']:.2f} & {c['duracao_h']:.2f} & "
            f"{c['energia_gpu_wh']:.0f} & {c['agreg_n5_s']:.1f} & {c['agreg_n10_s']:.1f} & "
            f"{f3(testes[e]['AP_VOC'])} \\\\")
    escrever(args.tabelas / "cost.tex", "\n".join([
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Cost of federated training (5 clients, 30 rounds, 1 local epoch, one NVIDIA "
        r"H200). Communication counts download and upload of fp32 weights. Energy is the GPU "
        r"energy of client training read from the NVML counter. Aggregation time is measured "
        r"with the real client states, replicated to emulate $N=10$. The centralized baseline "
        r"took " + f"{custos['central']['duracao_h']:.2f}" + r"\,h for 30 epochs.}",
        r"\label{tab:cost}", r"\small",
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r"Strategy & MB/transfer & Comm.\ (GB) & Time (h) & Energy (Wh) & "
        r"Aggr.\ $N{=}5$ (s) & Aggr.\ $N{=}10$ (s) & AP$_{0.1}$ \\", r"\midrule",
        *corpo, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]))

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
    fig_pareto(plt, args.figuras, custos, testes)
    fig_laminas(plt, args.figuras, tab_lam, laminas)
    for nome in ("curves_ap_round", "pareto_ap_time", "recall_per_slide"):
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
