"""Avaliação determinística de uma política (1 ou 2 ações) numa tarefa: sucesso, tempo, resets e erro de regime por alvo."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np


def avaliar_politica(
    predizer: Callable[[np.ndarray], np.ndarray],     # obs -> ação (determinística)
    criar_env: Callable[[int], Any],                  # semente -> ambiente
    sementes: Sequence[int],
    alvos: Optional[Sequence[Tuple[float, float]]] = None,
    max_passos: int = 4000,        # só uma trava de segurança: o próprio ambiente encerra o episódio (sucesso ou tempo máximo de fase). Um limite de 1500 CORTAVA episódios válidos do protocolo (sucessos levam ~1100-2500 s)
) -> Dict[str, float]:
    alvos = list(alvos) if alvos else []
    suc, tempos, resets, cooler = [], [], [], []
    c_jan, c_fora, trocas = [], [], []
    fases_ok, paradas = [], []
    vies = [[] for _ in alvos]; extremo = [[] for _ in alvos]
    for s in sementes:
        env = criar_env(int(s)); o, _ = env.reset(seed=int(s)); T = []; F = []; H = []; info: Dict[str, Any] = {}; pedidos = 0; CF = []
        for _ in range(max_passos):
            a = np.asarray(predizer(o), dtype=np.float32).reshape(-1)
            o, _, te, tr, info = env.step(a)
            T.append(info["temp_real"]); F.append(info["fase_nome"]); H.append(float(info.get("tempo_hold_s", 0.0))); pedidos += int(info.get("cooler_pedido", 0))
            CF.append(int(info.get("cooler_pedido", 0)))
            if te or tr:
                break
        ok = bool(info.get("sucesso")); suc.append(ok)
        fases_ok.append(float(info.get("fases_concluidas", 0)))
        paradas.append("ok" if ok else str(info.get("fase_nome", "")).split("_")[0])
        if ok:
            tempos.append(len(T))
        cooler.append(100.0 * pedidos / max(1, len(T)))
        CFa = np.array(CF, dtype=float); Ha = np.array(H) > 0.0           # dentro da janela = cronômetro do hold rodando
        if Ha.any():
            c_jan.append(100.0 * float(CFa[Ha].mean()))
        if (~Ha).any():
            c_fora.append(100.0 * float(CFa[~Ha].mean()))
        trocas.append(float(np.abs(np.diff(CFa)).sum()) if len(CFa) > 1 else 0.0)
        T = np.array(T)
        resets.append(sum(1 for i in range(1, len(H)) if F[i] == F[i - 1] and H[i - 1] > 0 and H[i] == 0))
        for k, (alvo, tol) in enumerate(alvos):
            idx = [i for i, f in enumerate(F) if f.startswith(f"alvo{k + 1}_")]
            if idx:
                Tk = T[idx]; vies[k].append(float(np.mean(Tk[-30:] - alvo))); dentro = np.where(np.abs(Tk - alvo) <= tol)[0]
                if len(dentro):   # k = 0: vale (menor depois de entrar) | demais: pico (maior depois de entrar)
                    extremo[k].append(float(Tk[dentro[0]:].min() - alvo) if k == 0 else float(Tk[dentro[0]:].max() - alvo))
    m = lambda v: float(np.mean(v)) if len(v) else float("nan")
    out = dict(sucesso=float(np.mean(suc)), tempo=m(tempos), resets=float(np.mean(resets)), cooler_pct=m(cooler),
               cooler_janela_pct=m(c_jan), cooler_fora_pct=m(c_fora), trocas_cooler=m(trocas), fases_media=m(fases_ok))
    n_ep = max(1, len(paradas))
    for nome in ("estabilizacao", "desnaturacao", "anelamento", "extensao"):      # onde os episódios que FALHAM ficaram parados (fração de todos)
        out[f"parou_{nome}"] = float(sum(1 for p_ in paradas if p_ == nome)) / n_ep
    for k in range(len(alvos)):
        out[f"vies{k + 1}"] = m(vies[k]); out[f"extremo{k + 1}"] = m(extremo[k])
    out["abs_vies"] = m([abs(x) for v in vies for x in v])
    return out
