"""Cenários de simulação: variação da planta em 3 níveis, redes emuladas de A a E e a fábrica de ambientes de treino.

Níveis de planta, em torno dos parâmetros ajustados com os logs da bancada:
  'recal'      faixas estreitas, perto da bancada medida.
  'treino'     faixas alargadas, usadas para treinar o PPO e ajustar o PID.
  'pessimista' lado difícil (ambiente quente, aquecimento fraco, pouco resfriamento). Só para teste. Calibrado uma única vez para o PPO
               original travar em cerca de 25 % dos casos na rede E; na bancada foram 4 de 12.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from pcr_control.planta_bancada import ParametrosBancada, PlantaBancadaV2, PlantaComRede

# Parâmetros ajustados aos logs da bancada: b0, b1, bp, alpha0, alpha1, tau, tau_cooler, Tamb; atraso do aquecimento Lh = 6 s.
P_RECAL = (0.3352100739625772, 0.002611694369012256, 0.0, 0.0021592425489136125, 0.002863723219042417,
           14.334596445710165, 13.864966030110603, 31.38497354853252)
LH_RECAL = 6

# (tipo, lo, hi): 'x' multiplica o valor recalibrado; 'a' é valor absoluto. dLh soma ao atraso recalibrado; Lc é absoluto.
NIVEIS: Dict[str, Dict[str, Tuple]] = {
    "recal": dict(Tamb=("a", 28, 34), b0=("x", .90, 1.10), b1=("x", .9, 1.1), bp=("a", 0, .02), alpha0=("x", .90, 1.10),
                  alpha1=("x", .8, 1.2), tau=("a", 11, 18), dLh=(0, 1), Lc=(8, 20), tau_cooler=("a", 10, 20)),
    "treino": dict(Tamb=("a", 26, 36), b0=("x", .80, 1.20), b1=("x", .8, 1.2), bp=("a", 0, .03), alpha0=("x", .75, 1.25),
                   alpha1=("x", .7, 1.3), tau=("a", 9, 22), dLh=(-2, 2), Lc=(6, 22), tau_cooler=("a", 8, 24)),
    "pessimista": dict(Tamb=("a", 31, 37), b0=("x", .85, 1.05), b1=("x", 1.0, 1.3), bp=("a", 0, 1e-4), alpha0=("x", .7, 1.0),
                       alpha1=("x", .7, 1.3), tau=("a", 9, 22), dLh=(-2, 2), Lc=(6, 22), tau_cooler=("a", 8, 24)),
}

# Redes emuladas (atraso mínimo s, atraso máximo s, prob. de perda). A = sem degradação.
REDES: Dict[str, Optional[Tuple[float, float, float]]] = {
    "A": None, "B": (1.0, 3.5, 0.30), "C": (2.0, 7.0, 0.30), "D": (1.0, 3.5, 0.60), "E": (2.0, 7.0, 0.60),
}
# Peso de cada rede no treino. A rede E, em que o PPO original travou na bancada, tem o maior peso.
MISTURA_TREINO = {"A": 0.25, "B": 0.25, "C": 0.10, "D": 0.10, "E": 0.30}


class PlantaB(PlantaBancadaV2):
    """Planta v2 com os parâmetros recalibrados e a aleatorização de um dos níveis acima."""

    def __init__(self, *a: Any, nivel: str = "treino", faixas: Optional[Dict[str, Tuple]] = None, **k: Any) -> None:
        P = P_RECAL
        base = ParametrosBancada(b0=P[0], b1=P[1], bp=P[2], alpha0=P[3], alpha1=P[4], tau=P[5], Lh=LH_RECAL, Lc=12, tau_cooler=P[6], Tamb=P[7])
        super().__init__(parametros=base, *a, **k)
        self.faixas = copy.deepcopy(faixas if faixas is not None else NIVEIS[nivel])

    @staticmethod
    def _s(r: Any, f: Tuple, ref: float) -> float:
        return ref * float(r.uniform(f[1], f[2])) if f[0] == "x" else float(r.uniform(f[1], f[2]))

    def reset(self) -> float:
        r = self._rng
        b = self.base
        F = self.faixas
        ef = b.como_dict()
        for _ in range(100):
            ef = b.como_dict()
            ef["Tamb"] = self._s(r, F["Tamb"], b.Tamb)
            ef["b0"] = self._s(r, F["b0"], b.b0)
            ef["b1"] = self._s(r, F["b1"], b.b1)
            ef["bp"] = self._s(r, F["bp"], 0.0)
            ef["alpha0"] = self._s(r, F["alpha0"], b.alpha0)
            ef["alpha1"] = self._s(r, F["alpha1"], b.alpha1)
            ef["tau"] = self._s(r, F["tau"], 0.0)
            ef["Lh"] = max(2, int(b.Lh + r.integers(F["dLh"][0], F["dLh"][1] + 1)))
            ef["Lc"] = int(r.integers(F["Lc"][0], F["Lc"][1] + 1))
            ef["tau_cooler"] = self._s(r, F["tau_cooler"], 0.0)
            ef["resolucao"] = 0.25 if r.random() < 0.8 else 0.0
            if self.comando_de_regime(ef, 95.0) <= self.COMANDO_MAXIMO_95:        # a planta precisa conseguir chegar a 95 °C
                break
        self.aleatorizar = False
        super().reset()
        self.aleatorizar = True
        self.ef = ef
        self._T = float(min(ef["Tamb"] + r.uniform(-0.5, 5.0), 40.0))
        self._ultima_medida, _ = self._medir(permitir_repetida=False)
        return self._ultima_medida


class PlantaComRedeMista(PlantaComRede):
    """Sorteia, a cada episódio, uma das redes A-E (pesos em `mistura`)."""

    def __init__(self, planta: Any, mistura: Optional[Dict[str, float]] = None, semente: int = 0) -> None:
        super().__init__(planta, p_rede=1.0, semente=semente)
        m = dict(MISTURA_TREINO if mistura is None else mistura)
        self._nomes = list(m)
        p = np.asarray([m[n] for n in self._nomes], dtype=float)
        self._pesos = p / p.sum()
        self.nome_rede = "A"

    def reset(self) -> float:
        nome = str(self._nomes[int(self._rng.choice(len(self._nomes), p=self._pesos))])
        cfg = REDES[nome]
        self.nome_rede = nome
        if cfg is None:
            self.p_rede = 0.0
        else:
            self.p_rede = 1.0
            self.atraso_min, self.atraso_max, self.prob_perda = cfg
        return super().reset()


class PlantaComRedeFixa(PlantaComRede):
    """Uma rede fixa (A-E) em todos os episódios: para avaliação."""

    def __init__(self, planta: Any, rede: str, semente: int = 0) -> None:
        cfg = REDES[rede]
        if cfg is None:
            super().__init__(planta, p_rede=0.0, semente=semente)
        else:
            super().__init__(planta, p_rede=1.0, atraso_min=cfg[0], atraso_max=cfg[1], prob_perda=cfg[2], semente=semente)
        self.nome_rede = rede


class PenalidadeAcima(gym.Wrapper):
    """Wrapper gym: desconta da recompensa o tempo em que a temperatura fica ACIMA do alvo no anelamento (descida), depois de uma carência.

    Mira exatamente o modo de falha visto na bancada (ficar 1-5 °C acima de 55 °C por >1000 s). Por passo, depois de `carencia_s` segundos na
    fase: -peso * min((T - alvo - tol) / tol, teto). Não muda nada nas outras fases nem enquanto a descida normal ainda está em curso.
    """

    def __init__(self, env: Any, peso: float = 10.0, carencia_s: float = 200.0, teto: float = 5.0) -> None:
        super().__init__(env)
        self.peso = float(peso)
        self.carencia_s = float(carencia_s)
        self.teto = float(teto)
        self._fase = None
        self._t_fase = 0.0

    def reset(self, **k: Any) -> Any:
        self._fase = None
        self._t_fase = 0.0
        return self.env.reset(**k)

    def step(self, a: Any) -> Any:
        obs, r, te, tr, info = self.env.step(a)
        fase = info.get("fase_nome")
        if fase != self._fase:
            self._fase = fase
            self._t_fase = 0.0
        self._t_fase += 1.0
        if self.peso > 0.0 and str(fase).startswith("anelamento") and self._t_fase > self.carencia_s:
            tol = float(info.get("tolerancia", 1.0)) or 1.0
            acima = float(info["temp_real"]) - float(info["setpoint"]) - tol
            if acima > 0.0:
                r = float(r) - self.peso * min(acima / tol, self.teto)
        return obs, r, te, tr, info


def fabricar_env(a: Dict[str, Any], semente: int) -> Any:
    """Cria um ambiente de treino (função de módulo, para funcionar com SubprocVecEnv): protocolo completo, 1 ação (Peltier), observação de 24 números (19mais3v),
    recompensa final, shield clamp_only; planta 'treino' + rede mista; opcionalmente com a penalidade de ficar acima do alvo."""
    from pcr_control.env_3var import AcaoUnica, TermocicladorEnv2Acoes
    from pcr_control.safety_shield import SafetyShield, ShieldedEnv
    from pcr_control.termociclador_env import TOLERANCIAS_FINAIS, perfil_pcr

    base = PlantaB(nivel=a.get("nivel", "treino"), p_inicio_quente=float(a.get("p_quente", 0.5)), semente=semente)
    planta = PlantaComRedeMista(base, a.get("mistura"), semente=semente)
    tol_p = tuple(a["tolerancias"]) if a.get("tolerancias") is not None else TOLERANCIAS_FINAIS
    env = AcaoUnica(TermocicladorEnv2Acoes(planta, perfil=perfil_pcr(2, tol_p), historico=40, recompensa="final", params_recompensa=a.get("params"),
                                           ciclos_range=tuple(a.get("ciclos_range", (1, 3))), tolerancias=tol_p, obs_modo=a.get("obs_modo", "19mais3v"),
                                           penalidade_cruzada=0.0, custo_cooler=0.0, regra_firmware=True))
    env = ShieldedEnv(env, SafetyShield("clamp_only"), penalidade_intervencao=0.0, limitar_cooler=False)
    if float(a.get("peso_acima", 0.0)) > 0.0:
        env = PenalidadeAcima(env, peso=float(a["peso_acima"]), carencia_s=float(a.get("carencia_acima_s", 200.0)))
    return env
