"""Camada de segurança desacoplada + wrapper Gymnasium.

Modos:
    "clamp_only"  sanitização, limites [-1,1], slew-rate estrito e corte térmico
                  de 98 °C (ideal para validar um PPO "puro").
    "completo"    tudo acima + preditor antecipatório de rampa com frenagem, que
                  usa um modelo térmico da BANCADA REAL (atraso + inércia de ~18 s +
                  ganho de aquecimento que cai com a temperatura) e os comandos já
                  em trânsito para prevenir overshoot/undershoot.
    "treino"      as REGRAS DO SHIELD ORIGINAL com que o PPO foi treinado e validado
                  (sustentação em 95 °C, amortecedor em 55 °C e faixas de potência em
                  72 °C) + slew-rate estrito + corte de 98 °C. No pipeline original,
                  essas regras rodavam MESMO no modo "clamp_only": o PPO nunca operou
                  "puro". Não usa o preditor.
    "treino_fiel" igual a "treino", mas com o limite de variação do shield original
                  (só limita SUBIDAS de u quando u > 0 e u_anterior >= 0; descidas e
                  inversões de sinal são livres). Serve para reproduzir o treino; para
                  a bancada prefira "treino", que protege a ponte H nas inversões.

Ordem de aplicação (o corte térmico é sempre a última palavra):
    1. sanitização            NaN/Inf/None -> 0                     (entrada_invalida)
    2. limites do atuador     u em [-1, +1]                         (limite_atuador)
    3. regras do treino       só em "treino"/"treino_fiel" (nomes originais dos motivos)
    4. slew-rate              |u - u_anterior| <= slew_max          (slew_rate)
    5. preditor (completo)    reduz u para evitar sobressinal       (frenagem_preditiva)
    6. corte térmico          T >= 98 °C -> u = -0.5, ignora slew   (temp_emergencia)

Este módulo não importa outros submódulos do pacote (apenas `float_seguro`).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from pcr_control.config import obter_config

from pcr_control import float_seguro

MODOS = ("clamp_only", "completo", "treino", "treino_fiel")
MODOS_TREINO = ("treino", "treino_fiel")


@dataclass
class ResultadoShield:
    u: float
    interveio: bool
    motivo: str


class SafetyShield:
    """Filtro de segurança sobre o comando u (ver docstring do módulo).

    Modelo térmico do preditor (modo "completo"), recalibrado com DOIS ensaios
    reais na bancada (um com PID e outro com PPO; ajuste num ensaio, teste no outro):

        P_k      = beta_h(T_k) * max(u[k-Lh], 0) + beta_c * min(u[k-Lc], 0)
        beta_h   = max(0.05, beta_heat - beta_heat_declive * (T_k - T_amb))
        pf_{k+1} = pf_k + (P_k - pf_k) / tau          (inércia térmica de ~18 s)
        dT_k     = pf_k - alpha * (T_k - T_amb)

    Em relação ao modelo nominal antigo (ganho constante e só atraso puro), o erro de
    previsão a 20 s caiu de ~1,7 °C para ~0,3 °C. O atraso de RESFRIAMENTO não é
    identificável com esses dados (de 0 a 13 s o ajuste quase não muda): o valor
    padrão (8 s) é um compromisso entre o ajuste e a identificação original (13 s).

    ATENÇÃO: este modelo descreve a BANCADA REAL. O gêmeo digital `PlantaFOPDT`
    (usado em `simular`) segue o modelo de treino do PPO, mais rápido; em simulação o
    preditor, portanto, freia menos do que freará na bancada.
    """

    def __init__(
        self,
        modo: str = "completo",
        temp_emergencia: Optional[float] = None,
        u_emergencia: Optional[float] = None,
        slew_max: Optional[float] = None,
        margem_previsao: Optional[float] = None,
        # Modelo térmico usado SOMENTE pelo preditor (modo completo)
        temp_ambiente: float = 25.5,
        alpha: float = 0.00197,
        beta_heat: float = 0.338,
        beta_heat_declive: float = 0.0018,
        beta_cool: float = 0.113,
        atraso_heat_passos: int = 7,
        atraso_cool_passos: int = 8,
        tau_potencia: float = 18.0,
        horizonte_extra: Optional[int] = None,
        tolerancia: float = 1.0e-6,
    ) -> None:
        _cs = obter_config()["safety_shield"]       # padrões do shield: ver config.yaml (safety_shield)
        temp_emergencia = float(_cs["temp_max_absoluta"]) if temp_emergencia is None else temp_emergencia
        u_emergencia = float(_cs["u_emergencia"]) if u_emergencia is None else u_emergencia
        slew_max = float(_cs["delta_u_max"]) if slew_max is None else slew_max
        margem_previsao = float(_cs["margem_previsao"]) if margem_previsao is None else margem_previsao
        if modo not in MODOS:
            raise ValueError(f"modo deve ser um de {MODOS}")
        if tau_potencia < 1.0:
            raise ValueError("tau_potencia deve ser >= 1 passo")
        self.modo = modo
        self.temp_emergencia = float(temp_emergencia)
        self.u_emergencia = float(u_emergencia)
        self.slew_max = float(slew_max)
        self.margem_previsao = float(margem_previsao)
        self.temp_ambiente = float(temp_ambiente)
        self.alpha = float(alpha)
        self.beta_heat = float(beta_heat)
        self.beta_heat_declive = float(beta_heat_declive)
        self.beta_cool = float(beta_cool)
        self.atraso_heat = int(atraso_heat_passos)
        self.atraso_cool = int(atraso_cool_passos)
        self.tau = float(tau_potencia)
        extra = int(3.0 * self.tau) if horizonte_extra is None else int(horizonte_extra)
        self.horizonte = max(self.atraso_heat, self.atraso_cool) + extra
        self.tolerancia = float(tolerancia)

        # precisa de max(atrasos) + 1 comandos para indexar u[k - atraso]
        self._tamanho_hist = max(self.atraso_heat, self.atraso_cool) + 1
        self.reset()

    # ------------------------------------------------------------------
    def sincronizar(self, u_anterior: float) -> None:
        """Declara qual foi o último comando aplicado (usado quando o episódio NÃO começa parado,
        como o início quente do treino: a planta já vem com o histórico de comandos de regime)."""
        u = float(max(-1.0, min(1.0, u_anterior)))
        self._u_anterior = u
        self._hist_u = deque([u] * self._tamanho_hist, maxlen=self._tamanho_hist)

    def reset(self) -> None:
        self._u_anterior = 0.0
        self._hist_u: Deque[float] = deque([0.0] * self._tamanho_hist, maxlen=self._tamanho_hist)
        self._pf = 0.0                       # potência térmica filtrada (estado do modelo)
        self._ultima_temp: Optional[float] = None
        self.total_passos = 0
        self.total_intervencoes = 0
        self.contagem_motivos: Dict[str, int] = {}

    @property
    def taxa_intervencao(self) -> float:
        return self.total_intervencoes / self.total_passos if self.total_passos else 0.0

    # ------------------------------------------------------------------
    def _beta_h(self, temp: float) -> float:
        return max(0.05, self.beta_heat - self.beta_heat_declive * (temp - self.temp_ambiente))

    def _potencia(self, seq: List[float], temp: float) -> float:
        """Potência térmica P_k para a temperatura `temp`; `seq` termina no comando u[k]."""
        u_aquec = max(0.0, seq[-1 - self.atraso_heat])
        u_resf = min(0.0, seq[-1 - self.atraso_cool])
        return self._beta_h(temp) * u_aquec + self.beta_cool * u_resf

    def _prever(self, temp: float, u0: float) -> Tuple[float, float]:
        """Pico e vale previstos se u0 for aplicado agora e depois frenado no ritmo do slew.

        Parte do estado atual: `temp` é a ÚLTIMA temperatura medida (anterior a u0),
        `self._hist_u` termina no último comando já aplicado e `self._pf` é a potência
        filtrada naquele instante. O candidato u0 só passa a valer no passo seguinte,
        como na convenção temporal do ajuste do modelo.
        """
        seq: List[float] = list(self._hist_u)
        pf = self._pf
        t_sim = temp
        pico = temp
        vale = temp
        u_k = u0
        for j in range(self.horizonte):
            if j > 0:
                seq.append(u_k)
                if u_k > 0.0:
                    u_k = max(0.0, u_k - self.slew_max)
                elif u_k < 0.0:
                    u_k = min(0.0, u_k + self.slew_max)
            p = self._potencia(seq, t_sim)
            t_sim += pf - self.alpha * (t_sim - self.temp_ambiente)
            pf += (p - pf) / self.tau
            pico = max(pico, t_sim)
            vale = min(vale, t_sim)
        return pico, vale

    def _frear(self, temp: float, setpoint: float, u_slew: float) -> float:
        """Reduz u (respeitando o slew) para evitar sobressinal previsto."""
        if u_slew > 0.0:
            limite = setpoint + self.margem_previsao
            if self._prever(temp, u_slew)[0] <= limite:
                return u_slew
            inferior = min(u_slew, max(self._u_anterior - self.slew_max, 0.0))
            if self._prever(temp, inferior)[0] > limite:
                return inferior
            bom, ruim = inferior, u_slew
            for _ in range(14):
                meio = 0.5 * (bom + ruim)
                if self._prever(temp, meio)[0] <= limite:
                    bom = meio
                else:
                    ruim = meio
            return bom
        if u_slew < 0.0:
            limite = setpoint - self.margem_previsao
            if self._prever(temp, u_slew)[1] >= limite:
                return u_slew
            superior = max(u_slew, min(self._u_anterior + self.slew_max, 0.0))
            if self._prever(temp, superior)[1] < limite:
                return superior
            bom, ruim = superior, u_slew
            for _ in range(14):
                meio = 0.5 * (bom + ruim)
                if self._prever(temp, meio)[1] >= limite:
                    bom = meio
                else:
                    ruim = meio
            return bom
        return u_slew

    # ------------------------------------------------------------------
    @staticmethod
    def _regras_treino(u: float, temp: float, sp: float) -> Tuple[float, Optional[str]]:
        """Regras (a)-(d) da primeira versão do shield, aplicadas antes do limite de variação.

        Mantidas para reproduzir os primeiros treinos. Duas observações sobre aquela versão:
          - A `velocidade` que ele recebia era SEMPRE 0,0 (o env de treino atualiza
            `ultima_temp` e `last_temp_real` no mesmo passo, e o wrapper calcula a
            diferença antes do passo seguinte). Logo, os ramos que dependem do sinal da
            velocidade em 72 °C nunca dispararam no treino; mantê-los inertes aqui
            reproduz a distribuição de treino.
          - O corte de 98 °C do original só agia quando u > 0; aqui o corte de
            emergência do próprio shield (u = -0.5 incondicional) continua por cima.
        """
        velocidade = 0.0
        motivo: Optional[str] = None

        # (b) trava de sustentação em desnaturação (95 °C)
        if sp >= 90.0 and temp < 93.0:
            if u < 0.50:
                u = 0.50
                motivo = "sustentacao_aquecimento"

        # (c) amortecedor dinâmico em anelamento (55 °C)
        if abs(sp - 55.0) < 1.0 and temp < 55.0:
            if temp < 53.5:
                if u > 0.70:
                    u = 0.70
                    motivo = "reaquecimento_forte_55c"
            else:
                if u > 0.35:
                    u = 0.35
                    motivo = "amortecedor_suave_55c"

        # (d) amortecedor em extensão (72 °C)
        if abs(sp - 72.0) < 1.0:
            if temp < 69.0:
                if u > 0.70:
                    u = 0.70
                    motivo = "rampa_subida_72c"
            elif 69.0 <= temp < 70.5:
                if u > 0.25:
                    u = 0.25
                    motivo = "freio_69c_72c"
            elif 70.5 <= temp < 71.5:
                if velocidade > 0 and u > 0.10:
                    u = 0.10
                    motivo = "freio_70c_72c"
                elif velocidade < 0 and u < 0.25:
                    u = 0.25
                    motivo = "resgate_71c_72c"
            elif 71.5 <= temp < 72.0:
                if velocidade > 0 and u > 0.02:
                    u = 0.02
                    motivo = "pouso_suave_72c"
                elif velocidade < 0 and u < 0.20:
                    u = 0.20
                    motivo = "resgate_pouso_72c"
            elif 72.0 <= temp <= 73.0:
                if u > 0.0:
                    u = 0.0
                    motivo = "corte_aquecimento_72c"
            elif temp > 73.0:
                if u > -0.15:
                    u = -0.15
                    motivo = "resfriamento_suave_72c"

        return u, motivo

    # ------------------------------------------------------------------
    def _decidir(
        self, u: Any, temp: Any, setpoint: Optional[Any] = None
    ) -> Tuple[float, List[str], bool, float, float, bool]:
        """Calcula o comando a aplicar SEM alterar o estado interno.

        Devolve (u_saida, motivos, entrada_invalida, u_agente, temp_f, temp_valida).
        """
        motivos: List[str] = []

        # 1. Sanitização
        u_bruto = float_seguro(u, float("nan"))
        entrada_invalida = math.isnan(u_bruto)
        if entrada_invalida:
            u_bruto = 0.0
            motivos.append("entrada_invalida")

        # 2. Limites do atuador
        u_agente = max(-1.0, min(1.0, u_bruto))
        if abs(u_agente - u_bruto) > self.tolerancia:
            motivos.append("limite_atuador")

        temp_f = float_seguro(temp, float("nan"))
        temp_valida = not math.isnan(temp_f)
        sp_f = float_seguro(setpoint, float("nan")) if setpoint is not None else float("nan")
        sp_valido = not math.isnan(sp_f)

        # 3. Regras do shield original (somente nos modos "treino" e "treino_fiel")
        u_pos_regras = u_agente
        if self.modo in MODOS_TREINO and temp_valida and sp_valido:
            u_pos_regras, motivo_regra = self._regras_treino(u_agente, temp_f, sp_f)
            if motivo_regra is not None:
                motivos.append(motivo_regra)

        # 4. Slew-rate
        if self.modo == "treino_fiel":
            # semântica do original: só limita SUBIDAS com u > 0 e u_anterior >= 0
            u_saida = u_pos_regras
            if u_saida > 0.0 and self._u_anterior >= 0.0 and (u_saida - self._u_anterior) > self.slew_max:
                u_saida = self._u_anterior + self.slew_max
        else:
            u_saida = max(self._u_anterior - self.slew_max, min(self._u_anterior + self.slew_max, u_pos_regras))
        if abs(u_saida - u_pos_regras) > self.tolerancia:
            motivos.append("slew_rate")

        # 5. Preditor antecipatório (somente no modo completo)
        if self.modo == "completo" and temp_valida and sp_valido:
            u_frenado = self._frear(temp_f, sp_f, u_saida)
            if abs(u_frenado - u_saida) > self.tolerancia:
                motivos.append("frenagem_preditiva")
            u_saida = u_frenado

        # 6. Corte térmico de emergência (sempre por último; ignora o slew)
        if temp_valida and temp_f >= self.temp_emergencia:
            u_saida = self.u_emergencia
            motivos.append("temp_emergencia")

        u_saida = max(-1.0, min(1.0, u_saida))
        return u_saida, motivos, entrada_invalida, u_agente, temp_f, temp_valida

    def _registrar(self, u_aplicado: float, temp_f: float, temp_valida: bool) -> None:
        """Atualiza o estado do modelo com o comando realmente aplicado neste passo.

        A potência filtrada avança com a temperatura medida agora e os comandos
        anteriores (o comando novo só entra no histórico depois).
        """
        if temp_valida:
            self._ultima_temp = temp_f
        if self._ultima_temp is not None:
            p = self._potencia(list(self._hist_u), self._ultima_temp)
            self._pf += (p - self._pf) / self.tau
        self._u_anterior = u_aplicado
        self._hist_u.append(u_aplicado)

    def aplicar(self, u: Any, temp: Any, setpoint: Optional[Any] = None) -> ResultadoShield:
        u_saida, motivos, entrada_invalida, u_agente, temp_f, temp_valida = self._decidir(
            u, temp, setpoint
        )
        interveio = entrada_invalida or abs(u_saida - u_agente) > self.tolerancia

        self._registrar(u_saida, temp_f, temp_valida)
        self.total_passos += 1
        motivo = "+".join(dict.fromkeys(motivos)) if (interveio and motivos) else "nenhum"
        if interveio and motivo == "nenhum":
            motivo = "ajuste"
        if interveio:
            self.total_intervencoes += 1
            for m in motivo.split("+"):
                self.contagem_motivos[m] = self.contagem_motivos.get(m, 0) + 1

        return ResultadoShield(u=float(u_saida), interveio=bool(interveio), motivo=motivo)


# ======================================================================
# Wrapper Gymnasium
# ======================================================================
class ShieldedEnv(gym.Wrapper):
    """Aplica o SafetyShield à ação antes de chegar ao ambiente.

    O ambiente interno recebe a ação JÁ protegida (e portanto grava no buffer de
    observação o comando realmente aplicado). A `info` devolvida ganha:
    u_agente, u_aplicado, shield_interveio e shield_motivo.
    """

    def __init__(
        self,
        env: gym.Env,
        shield: Optional[SafetyShield] = None,
        penalidade_intervencao: float = 0.5,
        limitar_cooler: bool = True,
    ) -> None:
        super().__init__(env)
        self.shield = shield if shield is not None else SafetyShield()
        self.penalidade_intervencao = float(penalidade_intervencao)
        self.limitar_cooler = bool(limitar_cooler)

    # Faixa em que o "cooler a mais" é permitido (a caracterização mostrou que fora dela ele só atrapalha:
    # no aquecimento até 95 °C ele tira potência, e a 95 °C a Peltier já fica perto do limite).
    COOLER_ALVO_MIN = 50.0
    COOLER_ALVO_MAX = 90.0
    COOLER_FOLGA = 0.5          # não liga se a temperatura está mais de 0,5 °C ABAIXO do alvo

    def _cooler_permitido(self, base: Any) -> bool:
        sp = getattr(base, "setpoint_atual", None)
        temp = getattr(base, "temp_atual", float("nan"))
        if sp is None or not np.isfinite(temp):
            return False
        return bool(self.COOLER_ALVO_MIN < float(sp) < self.COOLER_ALVO_MAX and float(temp) >= float(sp) - self.COOLER_FOLGA)

    def reset(self, **kwargs: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.shield.reset()
        resultado = self.env.reset(**kwargs)
        # Episódio que não começa parado (início quente do treino): o shield parte do mesmo
        # último comando que o ambiente. Na bancada o comando inicial é 0 e nada muda.
        u0 = float(getattr(self.env.unwrapped, "_u_anterior", 0.0))
        if u0 != 0.0:
            self.shield.sincronizar(u0)
        return resultado

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        base = self.env.unwrapped
        acao = np.asarray(action, dtype=np.float64).reshape(-1)
        u_agente = float(acao[0]) if acao.size > 0 else 0.0

        resultado = self.shield.aplicar(
            u_agente,
            getattr(base, "temp_atual", float("nan")),
            getattr(base, "setpoint_atual", None),
        )
        # O shield só mexe na potência da Peltier (1ª ação); as demais ações (ex.: cooler) passam direto.
        acao_final = np.array([resultado.u, *acao[1:]], dtype=np.float32)
        if self.limitar_cooler and acao.size > 1 and not self._cooler_permitido(base):
            acao_final[1] = 0.0           # trava do cooler: fora da faixa permitida, só vale a regra do firmware
        obs, recompensa, terminado, truncado, info = self.env.step(acao_final)
        if resultado.interveio:
            recompensa = float(recompensa) - self.penalidade_intervencao
        info = dict(info)
        info["u_agente"] = float_seguro(u_agente, 0.0, -1.0e3, 1.0e3)
        info["u_aplicado"] = resultado.u
        info["shield_interveio"] = int(resultado.interveio)
        info["shield_motivo"] = resultado.motivo
        return obs, float(recompensa), terminado, truncado, info
