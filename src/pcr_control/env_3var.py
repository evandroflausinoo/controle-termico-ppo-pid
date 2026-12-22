"""Ambiente com telemetria da potência e do cooler: o modelo enxerga 3 variáveis e age em 2.

OBSERVAÇÃO (45 números) = os 19 de sempre (temperatura, erro, alvo, velocidade e os últimos 13
comandos que a IA mandou) + 13 últimas leituras da POTÊNCIA que a ponte H aplicou de fato
+ 13 últimos estados do COOLER superior (0/1). Essas duas séries vêm na telemetria do ESP32,
no mesmo pacote da temperatura: com rede ruim (cenário B) elas atrasam e se perdem juntas.

AÇÃO (2 números):
  [0] potência da Peltier, de -1 a +1 (passa pela camada de segurança);
  [1] "ligar o cooler a mais", de 0 a 1 (>= 0,5 liga). A regra do firmware (u < -0,3) continua
      valendo: o cooler fica ligado se a regra OU a IA mandarem. Assim um modelo que ignore
      essa saída se comporta como um de 1 ação.

RECOMPENSA: a do treino original (`recompensa="treino"`) mais, opcionalmente,
  - `penalidade_reset_hold`: desconto quando o hold zera (a temperatura sai da janela depois de
    ter entrado), que é o "repetir a fase" que se quer evitar;
  - `penalidade_cooler`: desconto por troca de estado do cooler (evita liga/desliga inútil).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from pcr_control.termociclador_env import DIM_OBS, TAMANHO_BUFFER_U, TermocicladorEnv

DIM_OBS_3VAR = DIM_OBS + 2 * TAMANHO_BUFFER_U      # 19 + 13 + 13 = 45
LIMIAR_COOLER = 0.5


class TermocicladorEnv3Var(TermocicladorEnv):
    def __init__(
        self,
        planta: Any,
        perfil: Optional[list] = None,
        dt: float = 1.0,
        filtro_mediano: int = 3,
        recompensa: str = "simples",
        ciclos_range: Optional[Tuple[int, int]] = None,
        tolerancias: Optional[Tuple[float, float, float]] = None,
        penalidade_reset_hold: float = 0.0,
        penalidade_cooler: float = 0.0,
        tamanho_buffer: int = TAMANHO_BUFFER_U,
        regra_firmware: bool = True,
        params_recompensa: Optional[Any] = None,
        cooler_min_s: float = 0.0,
    ) -> None:
        super().__init__(
            planta, perfil=perfil, dt=dt, filtro_mediano=filtro_mediano, recompensa=recompensa,
            ciclos_range=ciclos_range, tolerancias=tolerancias, tamanho_buffer=tamanho_buffer,
            params_recompensa=params_recompensa,
        )
        # True: o cooler também liga pela regra do firmware (u < -0,3). False: SÓ o que a rede pede (0,0 ou 1,0 forçado).
        self.regra_firmware = bool(regra_firmware)
        # TEMPO MÍNIMO DE PERMANÊNCIA do cooler (s): depois de ligar ou desligar, o cooler só muda de estado de novo depois deste tempo.
        # 0 = desligado (comportamento original, idêntico ao validado). Só vale quando a rede COMANDA o cooler (2 ações).
        self.cooler_min_s = max(0.0, float(cooler_min_s))
        self._cooler_estado = False
        self._cooler_desde_s = 1e9
        if hasattr(planta, "definir_permanencia_cooler"):        # a mesma regra também no ÚLTIMO estágio (depois da rede emulada)
            planta.definir_permanencia_cooler(self.cooler_min_s)
        self.penalidade_reset_hold = float(penalidade_reset_hold)
        self.penalidade_cooler = float(penalidade_cooler)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32), high=np.array([1.0, 1.0], dtype=np.float32), dtype=np.float32
        )
        self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(6 + 3 * self.n_buf,), dtype=np.float32)
        self._zerar_extras(0.0)

    # ------------------------------------------------------------------
    def _zerar_extras(self, potencia_inicial: float) -> None:
        self._pot_buf: Deque[float] = deque([float(potencia_inicial)] * self.n_buf, maxlen=self.n_buf)
        self._cool_buf: Deque[float] = deque([0.0] * self.n_buf, maxlen=self.n_buf)
        self._cooler_anterior = 0.0
        self._hold_anterior = 0.0
        self._fases_anteriores = 0

    def _extras_telemetria(self) -> Tuple[float, ...]:
        return (
            float(getattr(self.planta, "u_aplicado_ultimo", 0.0)),
            float(getattr(self.planta, "cooler_ultimo", 0.0)),
        )

    def _aplicar_permanencia(self, pedido: bool) -> bool:
        """Estado do cooler depois da regra de permanência: trocar só se já passaram `cooler_min_s` segundos desde a última troca."""
        if self.cooler_min_s <= 0.0:
            self._cooler_estado = pedido
            return pedido
        self._cooler_desde_s += float(getattr(self, "dt", 1.0))
        if pedido != self._cooler_estado and self._cooler_desde_s >= self.cooler_min_s:
            self._cooler_estado = pedido
            self._cooler_desde_s = 0.0
        return self._cooler_estado

    def _registrar_extras(self) -> None:
        if self._extras_vis:
            self._pot_buf.append(float(self._extras_vis[0]))
            self._cool_buf.append(float(self._extras_vis[1]))

    def _observacao(self) -> np.ndarray:
        base = super()._observacao()
        arr = np.concatenate([base, np.asarray(list(self._pot_buf) + list(self._cool_buf), dtype=np.float32)])
        arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
        return np.clip(arr, -3.0, 3.0).astype(np.float32)

    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed, options=options)
        u0 = float(getattr(self.planta, "u_inicial", 0.0)) if bool(getattr(self.planta, "inicio_quente", False)) else 0.0
        self._zerar_extras(u0)
        self._cooler_estado = False
        self._cooler_desde_s = 1e9
        # Último pacote de telemetria "recebido" antes do 1º passo: temperatura + potência + cooler
        self._pacote_vis = (float(self._temp_vis), float(u0), 0.0)
        self._extras_vis = (float(u0), 0.0)
        if hasattr(self.planta, "definir_ventoinha"):
            self.planta.definir_ventoinha(None if self.regra_firmware else 0.0)
        info = {
            "temp_real": self.temp_atual,
            "setpoint": self.setpoint_atual,
            "fase": self.fase,
            "cenario_rede": getattr(self.planta, "cenario", "A"),
        }
        return self._observacao(), info

    def step(self, action: Any):
        acao = np.asarray(action, dtype=np.float64).reshape(-1)
        pedido_bruto = bool(acao.size > 1 and acao[1] >= LIMIAR_COOLER)          # o que a rede PEDIU
        cooler_pedido = self._aplicar_permanencia(pedido_bruto)                   # o que vale depois da regra de permanência
        if hasattr(self.planta, "definir_ventoinha"):
            self.planta.definir_ventoinha(1.0 if cooler_pedido else (None if self.regra_firmware else 0.0))

        obs, recompensa, terminado, truncado, info = super().step(acao[:1])

        hold_agora = float(info.get("tempo_hold_s", 0.0))
        fases_agora = int(info.get("fases_concluidas", 0))
        fase_avancou = fases_agora > self._fases_anteriores
        reset_hold = bool(self._hold_anterior > 0.0 and hold_agora == 0.0 and not fase_avancou)
        if reset_hold:
            recompensa = float(recompensa) - self.penalidade_reset_hold
        if cooler_pedido != bool(self._cooler_anterior):
            recompensa = float(recompensa) - self.penalidade_cooler
        self._hold_anterior = 0.0 if fase_avancou else hold_agora
        self._fases_anteriores = fases_agora
        self._cooler_anterior = 1.0 if cooler_pedido else 0.0

        info = dict(info)
        info["cooler_pedido"] = int(pedido_bruto)
        info["cooler_aplicado"] = float(getattr(self.planta, "cooler_ultimo", 0.0))
        info["reset_hold"] = int(reset_hold)
        if self._extras_vis:
            info["potencia_vista"] = float(self._extras_vis[0])
            info["cooler_visto"] = float(self._extras_vis[1])
        return obs, float(recompensa), terminado, truncado, info


class TermocicladorEnv2Acoes(TermocicladorEnv3Var):
    """Ação [u_peltier, u_cooler], regra do firmware (u < -0,3) DESLIGADA no ambiente.

    O cooler liga se u_cooler >= 0,5 e fica desligado caso contrário (forçado nos dois sentidos). Use com
    ShieldedEnv(..., limitar_cooler=False): a rede assume a responsabilidade de frear; o corte de 98 °C continua.

    OBSERVAÇÃO (obs_modo)
      "compacto" (padrão): 6 (temperaturas, erro, alvo, velocidade) + 5 características condensadas do histórico = 11 números:
          potência da Peltier: média dos últimos 7 s (atraso de aquecimento) e dos últimos 21 s (inércia térmica) e o último valor;
          cooler: último estado e média dos últimos 25 s (o efeito do cooler é lento, 20-50 s).
      "bruto": 6 + `historico` comandos + `historico` potências vistas + `historico` estados do cooler (126 com historico=40).
    RECOMPENSA: além da recompensa base, desconta
      * `penalidade_cruzada` por passo em que a Peltier aquece forte (u > 0,5) com o cooler ligado (atuação em conflito);
      * `custo_cooler` por passo (= por segundo) com o cooler ligado (custo de energia/uso: força o uso pontual, não contínuo);
      * `penalidade_cooler` (herdada) por TROCA de estado do cooler.
    """

    N_FEATURAS_COMPACTAS = 5

    def __init__(self, planta: Any, perfil: Optional[list] = None, historico: int = 40, obs_modo: str = "compacto",
                 penalidade_cruzada: float = 3.0, custo_cooler: float = 0.0, regra_firmware: bool = False, **kw: Any) -> None:
        if obs_modo not in ("compacto", "bruto", "3var", "19mais3v", "19mais3v_fase"):
            raise ValueError("obs_modo deve ser 'compacto', 'bruto', '3var', '19mais3v' ou '19mais3v_fase'")
        kw.setdefault("penalidade_cooler", 1.0)
        self.obs_modo = obs_modo
        self.penalidade_cruzada = float(penalidade_cruzada)
        self.custo_cooler = float(custo_cooler)
        super().__init__(planta, perfil=perfil, tamanho_buffer=historico, regra_firmware=regra_firmware, **kw)
        if obs_modo in ("compacto", "3var"):
            self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(6 + self.N_FEATURAS_COMPACTAS,), dtype=np.float32)
        elif obs_modo == "19mais3v":      # a observação ORIGINAL de 19 números (6 + 13 comandos) INTACTA + 5 características de telemetria
            self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(6 + 13 + self.N_FEATURAS_COMPACTAS,), dtype=np.float32)
        elif obs_modo == "19mais3v_fase":  # os 24 números da '19mais3v' INTACTOS + 1: tempo na fase atual / 600 s (memória de fase)
            self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(6 + 13 + self.N_FEATURAS_COMPACTAS + 1,), dtype=np.float32)

    def _caracteristicas_compactas(self) -> np.ndarray:
        # 'compacto': potência = COMANDOS da própria rede (pós-shield). '3var': potência = a que a PONTE H REALMENTE APLICOU, vista pela
        # telemetria (com o mesmo atraso/perda da temperatura). Com rede ruim, comandado != aplicado: é aí que a 3ª variável traz informação nova.
        ub = np.asarray(self._pot_buf if self.obs_modo in ("3var", "19mais3v", "19mais3v_fase") else self._u_buf, dtype=np.float64)
        cb = np.asarray(self._cool_buf, dtype=np.float64)       # estado do cooler visto na telemetria
        return np.array([ub[-7:].mean(), ub[-21:].mean(), ub[-1], cb[-1], cb[-25:].mean()], dtype=np.float64)

    def _observacao(self) -> np.ndarray:
        if self.obs_modo == "bruto":
            return super()._observacao()
        base = TermocicladorEnv._observacao(self).astype(np.float64)
        if self.obs_modo == "19mais3v":      # superconjunto da observação original: nada do que a 1 variável vê é removido
            arr = np.concatenate([base[:6], base[-13:], self._caracteristicas_compactas()])
        elif self.obs_modo == "19mais3v_fase":   # idem + o tempo (s) desde que a fase atual começou, dividido por 600 (o limite usado para definir travamento)
            arr = np.concatenate([base[:6], base[-13:], self._caracteristicas_compactas(), [float(self._tempo_fase) / 600.0]])
        else:
            arr = np.concatenate([base[:6], self._caracteristicas_compactas()])
        arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
        return np.clip(arr, -3.0, 3.0).astype(np.float32)

    def step(self, action: Any):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        obs, recompensa, terminado, truncado, info = super().step(a)
        cruzado = bool(a.size > 1 and a[0] > 0.5 and a[1] >= LIMIAR_COOLER)
        if cruzado:
            recompensa = float(recompensa) - self.penalidade_cruzada
        if a.size > 1 and a[1] >= LIMIAR_COOLER:
            recompensa = float(recompensa) - self.custo_cooler
        info = dict(info)
        info["cruzado"] = int(cruzado)
        return obs, float(recompensa), terminado, truncado, info


class AcaoUnica(gym.ActionWrapper):
    """CONTROLE da comparação 1 x 2 ações: a rede controla só a Peltier (ação de 1 número); o cooler fica por conta da regra do
    firmware (u < -0,3). Combinado com TermocicladorEnv2Acoes(obs_modo='compacto', regra_firmware=True), dá '1 ação + a MESMA
    observação compacta da variante de 2 ações', o que separa o efeito da ação extra do efeito das características novas."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def action(self, action: Any) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        return np.array([a[0], 0.0], dtype=np.float32)
