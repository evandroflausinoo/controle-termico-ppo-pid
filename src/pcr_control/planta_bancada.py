"""Modelo da bancada (identificada em malha aberta) + emulador de rede + wrappers de treino.

PlantaBancadaV2
    Gêmeo digital identificado nos ensaios de caracterização (Peltier e cooler
    superior separados). Euler com dt = 1 s:

        T[n]  = T[n-1] + pf[n-1] - (alpha0 + alpha1 * fan_efetivo[n]) * (T[n-1] - Tamb)
        P     = max(0.05, b0 - b1 * (T[n-1] - Tamb)) * max(u[n-1-Lh], 0) + bp * min(u[n-1-Lc], 0)
        pf[n] = pf[n-1] + (P - pf[n-1]) / tau                      (inércia da potência)
        fan_efetivo: passa-baixas (constante tau_cooler) do estado do cooler superior, que o
                     firmware liga quando u < -0.3 (ou o valor forçado em `ventoinha=`).

    O cooler INFERIOR fica sempre ligado direto nos 12 V (já está dentro de alpha0).

    Com `aleatorizar=True` cada episódio sorteia parâmetros em torno dos valores identificados
    (ganhos ±10-20 %, inércia, atrasos, ambiente de 24 a 32 °C, resolução do sensor), o que
    torna a política robusta ao que os ensaios não conseguem fixar (por exemplo o atraso de
    resfriamento Lc, que não é identificável).

RedeSimulada
    Emulador de rede (atraso variável de 1 a 3,5 passos,
    perda de pacotes e comportamento de HOLD), com gerador aleatório próprio e semeável.

PlantaComRede
    Envolve uma planta e, a cada episódio, sorteia o cenário A (sem degradação) ou B (rede
    ruim). Em B, o comando passa pela fila de rede antes de chegar à planta (caminho do
    atuador) e o ambiente aplica a fila do sensor ao que a IA enxerga.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
from pcr_control.config import obter_config

LIMIAR_FAN = -0.3


# ======================================================================
# Parâmetros identificados
# ======================================================================
@dataclass(frozen=True)
class ParametrosBancada:
    b0: float = 0.371          # ganho de aquecimento a Tamb [°C/s com u = +1]
    b1: float = 0.00197        # queda do ganho com (T - Tamb)
    bp: float = 0.040          # resfriamento só da Peltier [°C/s com u = -1]
    alpha0: float = 0.00268    # perda de calor com o cooler superior desligado [1/s]
    alpha1: float = 0.00098    # perda extra com o cooler superior ligado [1/s]
    tau: float = 21.1          # inércia da potência [s]
    Lh: int = 7                # atraso de aquecimento [s]
    Lc: int = 12               # atraso de resfriamento [s] (não identificável: 8 a 24 s)
    tau_cooler: float = 30.0   # constante de tempo do efeito do cooler superior [s]
    Tamb: float = 30.0
    ruido: float = 0.05        # desvio do ruído de medida [°C]
    resolucao: float = 0.25    # resolução do DS18B20 a 10 bits [°C]

    def como_dict(self) -> Dict[str, float]:
        return asdict(self)


# ======================================================================
# Planta v2
# ======================================================================
class PlantaBancadaV2:
    """Interface das plantas do ambiente: reset() | step(u, dt) | tempo | emergencia | semear() | close()."""

    def __init__(
        self,
        parametros: Optional[ParametrosBancada] = None,
        aleatorizar: bool = True,
        p_inicio_quente: float = 0.0,
        p_leitura_repetida: float = 0.004,
        semente: int = 0,
    ) -> None:
        self.base = parametros or ParametrosBancada()
        self.aleatorizar = bool(aleatorizar)
        self.p_inicio_quente = float(p_inicio_quente)
        self.p_leitura_repetida = float(p_leitura_repetida)
        self._rng = np.random.default_rng(semente)
        self.tempo = 0.0
        self.emergencia = False
        self.inicio_quente = False
        self.u_inicial = 0.0
        self.ef: Dict[str, float] = self.base.como_dict()
        self._T = self.base.Tamb
        self._pf = 0.0
        self._fe = 0.0
        self._hist: Deque[float] = deque()
        self._ultima_medida = self.base.Tamb
        self._ventoinha_pendente: Optional[float] = None   # None = regra do firmware (u < -0.3)
        self.u_aplicado_ultimo = 0.0                       # o que a ponte H está aplicando (telemetria)
        self.cooler_ultimo = 0.0                           # estado do cooler superior (0/1) (telemetria)

    # Plantas sorteadas que exigem mais que isto para segurar 95 °C são descartadas (quase sem folga)
    COMANDO_MAXIMO_95 = 0.97

    @staticmethod
    def comando_de_regime(ef: Dict[str, float], temperatura: float) -> float:
        """Comando u que SEGURA `temperatura` em regime (cooler superior desligado)."""
        beta = max(0.05, ef["b0"] - ef["b1"] * (temperatura - ef["Tamb"]))
        return ef["alpha0"] * (temperatura - ef["Tamb"]) / beta

    # ------------------------------------------------------------------
    def semear(self, semente: Optional[int]) -> None:
        if semente is not None:
            self._rng = np.random.default_rng(int(semente))

    @property
    def temperatura_real(self) -> float:
        """Temperatura verdadeira do bloco (sem ruído e sem quantização), para análises."""
        return float(self._T)

    def definir_ventoinha(self, valor: Optional[float]) -> None:
        """Comando do cooler superior para os PRÓXIMOS passos: 1.0 liga (somado à regra do firmware);
        None deixa só a regra do firmware (u < -0.3). Os ensaios de caracterização usam `step(..., ventoinha=)`."""
        self._ventoinha_pendente = None if valor is None else float(valor)

    # ------------------------------------------------------------------
    def reset(self) -> float:
        r = self._rng
        b = self.base
        ef = b.como_dict()
        if self.aleatorizar:
            for _ in range(50):
                ef = b.como_dict()
                ef["Tamb"] = float(r.uniform(24.0, 32.0))
                ef["b0"] = b.b0 * float(r.uniform(0.90, 1.10))
                ef["bp"] = b.bp * float(r.uniform(0.80, 1.20))
                ef["alpha0"] = b.alpha0 * float(r.uniform(0.90, 1.10))
                ef["alpha1"] = b.alpha1 * float(r.uniform(0.80, 1.20))
                ef["tau"] = float(r.uniform(18.0, 25.0))
                ef["Lh"] = int(r.integers(6, 9))              # 6, 7 ou 8 s
                ef["Lc"] = int(r.integers(8, 21))             # 8 a 20 s
                ef["tau_cooler"] = float(r.uniform(20.0, 50.0))
                ef["resolucao"] = 0.25 if r.random() < 0.8 else 0.0
                if self.comando_de_regime(ef, 95.0) <= self.COMANDO_MAXIMO_95:
                    break         # descarta as (raras) plantas que não conseguem chegar a 95 °C
        self.ef = ef

        self.tempo = 0.0
        self.emergencia = False
        self._pf = 0.0
        self._fe = 0.0
        self._hist = deque()
        self._ventoinha_pendente = None
        self.u_aplicado_ultimo = 0.0
        self.cooler_ultimo = 0.0
        self.inicio_quente = bool(self.p_inicio_quente > 0.0 and r.random() < self.p_inicio_quente)
        self.u_inicial = 0.0

        if self.inicio_quente:
            # Começa a 95 °C em regime (como no fim da desnaturação), com o histórico de
            # comandos coerente com a potência que segura essa temperatura.
            self._T = float(95.0 + r.uniform(-0.5, 0.5))
            self._pf = ef["alpha0"] * (self._T - ef["Tamb"])
            beta = max(0.05, ef["b0"] - ef["b1"] * (self._T - ef["Tamb"]))
            u_ss = float(np.clip(self._pf / beta, 0.5, 1.0))
            self.u_inicial = u_ss
            self._hist = deque([u_ss] * (max(ef["Lh"], ef["Lc"]) + 2))
        else:
            self._T = float(min(ef["Tamb"] + r.uniform(-0.5, 5.0), 40.0))
        self._ultima_medida, _ = self._medir(permitir_repetida=False)
        return self._ultima_medida

    # ------------------------------------------------------------------
    def _medir(self, permitir_repetida: bool = True) -> Tuple[float, bool]:
        """Devolve (leitura, repetida). `repetida` imita o ValidadorLeitura da bancada, que descarta
        leituras inválidas (ex.: os 85,0 °C do DS18B20) e repete a última válida."""
        if permitir_repetida and self.p_leitura_repetida > 0 and self._rng.random() < self.p_leitura_repetida:
            return float(self._ultima_medida), True
        x = self._T + float(self._rng.normal(0.0, self.ef["ruido"]))
        res = self.ef["resolucao"]
        return (round(x / res) * res if res > 0 else x), False

    # ------------------------------------------------------------------
    def step(self, u: float, dt: Optional[float] = None, ventoinha: Optional[float] = None) -> Tuple[float, bool]:
        ef = self.ef
        u = float(np.clip(u, -1.0, 1.0))
        if ventoinha is None:
            ventoinha = self._ventoinha_pendente
        fan = (1.0 if float(ventoinha) >= 0.5 else 0.0) if ventoinha is not None else (1.0 if u < LIMIAR_FAN else 0.0)
        self.u_aplicado_ultimo = u
        self.cooler_ultimo = fan
        self._fe += (fan - self._fe) / max(1.0, ef["tau_cooler"])

        antigo = self._T
        self._T = antigo + self._pf - (ef["alpha0"] + ef["alpha1"] * self._fe) * (antigo - ef["Tamb"])

        j = len(self._hist) - 1
        uh = max(0.0, self._hist[j - ef["Lh"]]) if j - ef["Lh"] >= 0 else 0.0
        uc = min(0.0, self._hist[j - ef["Lc"]]) if j - ef["Lc"] >= 0 else 0.0
        potencia = max(0.05, ef["b0"] - ef["b1"] * (antigo - ef["Tamb"])) * uh + ef["bp"] * uc
        self._pf += (potencia - self._pf) / ef["tau"]
        self._hist.append(u)
        if len(self._hist) > 64:
            self._hist.popleft()      # só o fim importa (índices relativos); 64 > Lc máximo

        self.tempo += 1.0 if dt is None else float(dt)
        if self._T >= 98.0:
            self.emergencia = True

        medida, repetida = self._medir()
        self._ultima_medida = medida
        return medida, repetida

    def close(self) -> None:
        return None


# ======================================================================
# Emulador de rede
# ======================================================================
class RedeSimulada:
    """Atraso variável (jitter), perda de pacotes e HOLD, nos dois sentidos (atuador e sensor)."""

    def __init__(
        self,
        atraso_min: float = 1.0,
        atraso_max: float = 3.5,
        prob_perda: float = 0.3,
        semente: Optional[int] = None,
    ) -> None:
        self.atraso_min = float(atraso_min)
        self.atraso_max = float(atraso_max)
        self.prob_perda = float(prob_perda)
        self._rng = random.Random(semente)
        self._fila_atuador: Deque[Tuple[int, float]] = deque()
        self._fila_sensor: Deque[Tuple[int, float]] = deque()

    def _atraso_em_passos(self) -> int:
        return max(1, round(self._rng.uniform(self.atraso_min, self.atraso_max)))

    def enviar_atuador(self, passo: int, valor: float) -> None:
        if self._rng.random() < self.prob_perda:
            return  # pacote perdido
        chegada = passo + self._atraso_em_passos()
        self._fila_atuador.append((chegada, valor))

    def receber_atuador(self, passo: int, valor_anterior: float) -> Tuple[float, Dict[str, Any]]:
        valor = valor_anterior
        recebeu_novo = False
        restante: Deque[Tuple[int, float]] = deque()
        while self._fila_atuador:
            chegada, v = self._fila_atuador.popleft()
            if chegada <= passo:
                valor = v
                recebeu_novo = True
            else:
                restante.append((chegada, v))
        self._fila_atuador = restante
        return valor, {"pacote_novo": recebeu_novo}

    def enviar_sensor(self, passo: int, valor: float) -> None:
        if self._rng.random() < self.prob_perda:
            return
        chegada = passo + self._atraso_em_passos()
        self._fila_sensor.append((chegada, valor))

    def receber_sensor(self, passo: int, valor_anterior: float) -> Tuple[float, Dict[str, Any]]:
        valor = valor_anterior
        recebeu_novo = False
        restante: Deque[Tuple[int, float]] = deque()
        while self._fila_sensor:
            chegada, v = self._fila_sensor.popleft()
            if chegada <= passo:
                valor = v
                recebeu_novo = True
            else:
                restante.append((chegada, v))
        self._fila_sensor = restante
        return valor, {"pacote_novo": recebeu_novo}


# ======================================================================
# Planta com rede (cenário A ou B por episódio)
# ======================================================================
class PlantaComRede:
    """Sorteia o cenário a cada episódio: A (sem degradação) com prob. 1 - p_rede, B com prob. p_rede.

    No cenário B o comando passa pela fila do atuador (atraso/perda) antes de chegar à planta;
    o ambiente aplica a fila do sensor ao que a IA enxerga (`self.rede`). No cenário A,
    `self.rede` é None e nada muda.
    """

    def __init__(
        self,
        planta: Any,
        p_rede: float = 0.5,
        atraso_min: Optional[float] = None,
        atraso_max: Optional[float] = None,
        prob_perda: Optional[float] = None,
        semente: int = 0,
    ) -> None:
        self.planta = planta
        self.p_rede = float(p_rede)
        _r = obter_config()["rede_simulada"]       # padrões da rede ruim: ver config.yaml (rede_simulada)
        atraso_min = float(_r["atraso_min_s"]) if atraso_min is None else atraso_min
        atraso_max = float(_r["atraso_max_s"]) if atraso_max is None else atraso_max
        prob_perda = float(_r["prob_perda"]) if prob_perda is None else prob_perda
        self.atraso_min = atraso_min
        self.atraso_max = atraso_max
        self.prob_perda = prob_perda
        self._rng = np.random.default_rng(semente)
        self.rede: Optional[RedeSimulada] = None
        self.cenario = "A"
        self._passo = 0
        self._u_aplicado = 0.0
        self._v_pendente: Optional[float] = None
        self._pacote_aplicado: Tuple[float, Optional[float]] = (0.0, None)
        # Tempo mínimo de permanência do cooler no ÚLTIMO estágio (depois da rede emulada, logo antes da planta ou do ESP32). 0 = desligado.
        self.cooler_min_s = 0.0
        self._fan_estado = 0.0
        self._fan_desde_s = 1e9

    def definir_permanencia_cooler(self, segundos: float) -> None:
        """Depois de ligar ou desligar o cooler, ele só muda de estado de novo após `segundos` (vale para o que CHEGA à planta/ESP32)."""
        self.cooler_min_s = max(0.0, float(segundos))

    def _permanencia_final(self, v: float, dt: float) -> float:
        if self.cooler_min_s <= 0.0:
            return v
        pedido = 1.0 if float(v) >= 0.5 else 0.0
        self._fan_desde_s += float(dt)
        if pedido != self._fan_estado and self._fan_desde_s >= self.cooler_min_s:
            self._fan_estado = pedido
            self._fan_desde_s = 0.0
        return self._fan_estado

    # ---- interface de planta ----
    @property
    def tempo(self) -> float:
        return self.planta.tempo

    @property
    def emergencia(self) -> bool:
        return bool(getattr(self.planta, "emergencia", False))

    @property
    def inicio_quente(self) -> bool:
        return bool(getattr(self.planta, "inicio_quente", False))

    @property
    def u_inicial(self) -> float:
        return float(getattr(self.planta, "u_inicial", 0.0))

    @property
    def u_aplicado_ultimo(self) -> float:
        """Potência que chegou à ponte H no último passo (depois da fila do atuador, se houver)."""
        return float(self._u_aplicado)

    @property
    def cooler_ultimo(self) -> float:
        """Estado do cooler superior no último passo (0/1)."""
        valor = getattr(self.planta, "cooler_ultimo", None)
        if valor is not None:
            return float(valor)
        v = self._pacote_aplicado[1]
        if v is not None:                       # cooler FORÇADO (modelo de 2 ações): vale o que foi pedido, nos dois sentidos
            return 1.0 if v >= 0.5 else 0.0
        return 1.0 if self._u_aplicado < LIMIAR_FAN else 0.0     # sem pedido: regra do firmware (u < -0,3)

    def definir_ventoinha(self, valor: Optional[float]) -> None:
        """Comando do cooler superior (1.0 liga; None = só a regra do firmware). Viaja no mesmo pacote que `u`."""
        self._v_pendente = None if valor is None else float(valor)

    def semear(self, semente: Optional[int]) -> None:
        if semente is not None:
            self._rng = np.random.default_rng(int(semente) + 7919)
        self.planta.semear(semente)

    def reset(self) -> float:
        temp = self.planta.reset()
        ativa = bool(self._rng.random() < self.p_rede)
        self.cenario = "B" if ativa else "A"
        self.rede = (
            RedeSimulada(self.atraso_min, self.atraso_max, self.prob_perda, semente=int(self._rng.integers(2**31 - 1)))
            if ativa
            else None
        )
        self._passo = 0
        self._u_aplicado = self.u_inicial if self.inicio_quente else 0.0
        self._v_pendente = None
        self._pacote_aplicado = (self._u_aplicado, None)
        self._fan_estado = 0.0
        self._fan_desde_s = 1e9
        return temp

    def step(self, u: float, dt: Optional[float] = None) -> Tuple[float, bool]:
        self._passo += 1
        pacote = (float(u), self._v_pendente)
        if self.rede is not None:
            self.rede.enviar_atuador(self._passo, pacote)
            pacote_aplicado, _ = self.rede.receber_atuador(self._passo, self._pacote_aplicado)
        else:
            pacote_aplicado = pacote
        u_aplicado, v_aplicado = pacote_aplicado
        if v_aplicado is not None and self.cooler_min_s > 0.0:
            v_aplicado = self._permanencia_final(v_aplicado, float(dt) if dt else 1.0)     # permanência no ÚLTIMO estágio
            pacote_aplicado = (u_aplicado, v_aplicado)
        self._pacote_aplicado = pacote_aplicado
        self._u_aplicado = float(u_aplicado)
        if v_aplicado is not None:
            self.planta.definir_ventoinha(v_aplicado) if hasattr(self.planta, "definir_ventoinha") else None
        elif hasattr(self.planta, "definir_ventoinha"):
            self.planta.definir_ventoinha(None)
        return self.planta.step(self._u_aplicado, dt)

    def close(self) -> None:
        self.planta.close()
