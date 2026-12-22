"""Ambiente Gymnasium do termociclador PCR + gêmeo digital FOPDT da bancada.

Ação        Box(-1, 1, (1,))  : u (+ aquece, - resfria).
            O cooler superior NÃO é ação: o firmware o aciona a 100 % quando
            u < -0.3 (e o mantém desligado caso contrário).
Observação  Box(-3, 3, (19,)) :
            [T/100, T[-1]/100, T[-2]/100, (sp-T)/50, sp/100, (T - T[-1])/2]   (6 base)
            + 13 comandos passados (buffer FIFO, do mais antigo ao mais recente).
            A velocidade é a diferença entre duas leituras (sem dividir por dt),
            igual ao ambiente de treino.

Planta simulada (Euler, dt = 1 s), com tempo morto assimétrico:
    dT = beta_heat * max(u[k-Lh], 0) + beta_cool * min(u[k-Lc], 0)
         - alpha * (T - Tamb) + ruido

Filtro mediano (igual ao `_filtrar_temperatura` do treino): a temperatura que o
modelo enxerga é SEMPRE a mediana das últimas 3 leituras. Uma leitura é marcada
como glitch quando é um extremo da janela e está a mais de 10 °C da mediana.
A leitura bruta fica em info["temp_bruta"].

Máquina de estados (igual ao ambiente de treino):
  - Estabilização: 20 passos FIXOS (boot do sensor e preenchimento da memória),
    sem exigir temperatura nenhuma. Depois avança para a desnaturação.
  - Desnaturação, anelamento e extensão: 30 s CONTÍNUOS dentro da janela de
    tolerância; se a temperatura sair da janela o cronômetro ZERA.

`SuavizacaoAcao` reproduz o filtro do treino (média móvel das últimas 3 ações do
PPO). Ele deve envolver o ShieldedEnv por fora: ação -> suavização -> shield ->
planta, assim o corte térmico de emergência nunca é diluído pela média.

Recursos OPCIONAIS para treino (todos desligados por padrão; a bancada não os usa):
  - recompensa="treino": a `reward_fn` do ambiente de treino original (erro quadrático,
    bônus de janela, penalidades de sentido errado, de variação do atuador e de velocidade
    perto do alvo, -50 em timeout e acima de 98 °C). O padrão ("simples") é a recompensa leve
    usada nas simulações de controle.
  - ciclos_range=(a, b): sorteia o número de ciclos de cada episódio (como no treino).
  - Rede ruim: se a planta tiver o atributo `rede` (ver planta_bancada.PlantaComRede), a
    leitura que a IA enxerga passa pela fila do sensor (atraso/perda/HOLD), mas a lógica das
    fases e a recompensa usam a temperatura REAL (igual ao treino original).
  - Início quente: se a planta sinalizar `inicio_quente`, o episódio começa no anelamento a
    95 °C, com o histórico de comandos coerente com a planta.

O ambiente aceita qualquer "planta" com a interface:
    reset() -> float | step(u, dt) -> (temperatura, glitch) | tempo | emergencia
    semear(semente) | close()
(`PlantaFOPDT` abaixo ou `serial_backend.SerialBackend`). Nenhum import circular.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from pcr_control.config import obter_config, resolver_tolerancias
from gymnasium import spaces

from pcr_control import float_seguro
from pcr_control.recompensa import (
    PARAMETROS_FINAIS, ParametrosLab, recompensa_lab,
)

LIMIAR_FAN_AUTO = -0.3
TAMANHO_BUFFER_U = 13
LIMITE_GLITCH_C = 10.0   # salto acima do qual um extremo da janela é marcado como glitch
DIM_OBS = 6 + TAMANHO_BUFFER_U


def fan_automatico(u: float) -> float:
    """Regra do cooler superior (idêntica à do firmware)."""
    return 1.0 if u < LIMIAR_FAN_AUTO else 0.0


# ======================================================================
# Perfil PCR
# ======================================================================
@dataclass(frozen=True)
class Etapa:
    nome: str
    setpoint: float
    tolerancia: float
    hold_s: float
    tempo_max_s: float
    fixa: bool = False   # True: dura exatamente `hold_s` passos, sem checar a temperatura


# Os conjuntos de tolerância (desnaturação, anelamento, extensão) vêm de config.yaml (seção tolerancias_nomeadas); estes nomes são atalhos.
TOLERANCIAS_ATUAIS = resolver_tolerancias("atuais")       # padrão: (1.3, 1.5, 1.5)
TOLERANCIAS_NOMINAIS = resolver_tolerancias("nominais")   # padrão: (1.0, 1.0, 1.2)
TOLERANCIAS_FINAIS = resolver_tolerancias("finais")       # padrão: (1.0, 1.0, 1.5), as dos ensaios e das avaliações


def perfil_pcr(ciclos: int = 2, tolerancias: Optional[Tuple[float, float, float]] = None) -> List[Etapa]:
    """Estabilização fixa de 20 passos + N ciclos de desnaturação/anelamento/extensão.

    `tolerancias` = (desnaturação, anelamento, extensão) em °C; o padrão são as atuais (1,3 / 1,5 / 1,5).
    """
    c = obter_config()["pcr_profile"]          # temperaturas, tolerâncias, tempos de sustentação e máximos: ver config.yaml
    tol_d, tol_a, tol_e = resolver_tolerancias(tolerancias)     # None -> as de pcr_profile; aceita nome ('finais') ou 3 números
    etapas = [Etapa("estabilizacao", float(c["temp_estabilizacao"]), float(c["tolerancia_estabilizacao_c"]),
                    float(c["tempo_estabilizacao_s"]), float(c["tempo_estabilizacao_s"]), fixa=True)]
    for i in range(1, max(1, int(ciclos)) + 1):
        etapas.append(Etapa(f"desnaturacao_{i}", float(c["temp_desnaturacao"]), float(tol_d), float(c["tempo_hold_desnaturacao_s"]), float(c["tempo_max_desnaturacao_s"])))
        etapas.append(Etapa(f"anelamento_{i}", float(c["temp_anelamento"]), float(tol_a), float(c["tempo_hold_anelamento_s"]), float(c["tempo_max_anelamento_s"])))
        etapas.append(Etapa(f"extensao_{i}", float(c["temp_extensao"]), float(tol_e), float(c["tempo_hold_extensao_s"]), float(c["tempo_max_extensao_s"])))
    return etapas


# ======================================================================
# Gêmeo digital FOPDT lento
# ======================================================================
class PlantaFOPDT:
    def __init__(
        self,
        dt: Optional[float] = None,
        temp_ambiente: Optional[float] = None,
        alpha: Optional[float] = None,
        alpha_faixa: Optional[Tuple[float, float]] = None,
        beta_heat: Optional[float] = None,
        beta_cool: Optional[float] = None,
        atraso_heat_s: Optional[float] = None,
        atraso_cool_s: Optional[float] = None,
        ruido: Optional[float] = None,
        resolucao: float = 0.0,
        randomizar: bool = False,
        semente: Optional[int] = None,
        temp_emergencia: float = 98.0,
    ) -> None:
        _c = obter_config()            # parâmetros do gêmeo digital simples: ver config.yaml (thermal_model, dead_time, domain_randomization)
        _tm, _dt, _dr = _c["thermal_model"], _c["dead_time"], _c["domain_randomization"]
        dt = float(_tm["dt"]) if dt is None else dt
        temp_ambiente = float(_tm["Tamb"]) if temp_ambiente is None else temp_ambiente
        alpha = float(_tm["alpha"]) if alpha is None else alpha
        alpha_faixa = (float(_dr["alpha_min"]), float(_dr["alpha_max"])) if alpha_faixa is None else alpha_faixa
        beta_heat = float(_tm["beta_heat"]) if beta_heat is None else beta_heat
        beta_cool = float(_tm["beta_cool"]) if beta_cool is None else beta_cool
        atraso_heat_s = float(_dt["L_heat_s"]) if atraso_heat_s is None else atraso_heat_s
        atraso_cool_s = float(_dt["L_cool_s"]) if atraso_cool_s is None else atraso_cool_s
        ruido = float(_tm["noise_std"]) if ruido is None else ruido
        self.dt = float(dt)
        self.temp_ambiente = float(temp_ambiente)
        self.alpha_nominal = float(alpha)
        self.alpha_faixa = (float(alpha_faixa[0]), float(alpha_faixa[1]))
        self.beta_heat_nominal = float(beta_heat)
        self.beta_cool_nominal = float(beta_cool)
        self.atraso_heat_s = float(atraso_heat_s)
        self.atraso_cool_s = float(atraso_cool_s)
        self.ruido = float(ruido)
        self.resolucao = float(resolucao)
        self.randomizar = bool(randomizar)
        self.temp_emergencia = float(temp_emergencia)
        self._rng = np.random.default_rng(semente)

        self._alpha = self.alpha_nominal
        self._beta_heat = self.beta_heat_nominal
        self._beta_cool = self.beta_cool_nominal
        self._passos_heat = int(round(self.atraso_heat_s / self.dt))
        self._passos_cool = int(round(self.atraso_cool_s / self.dt))
        self._hist_u: Deque[float] = deque([0.0], maxlen=1)
        self._temp = self.temp_ambiente
        self._tempo = 0.0
        self.emergencia = False
        self.motivo_emergencia = ""

    # ------------------------------------------------------------------
    @property
    def tempo(self) -> float:
        return self._tempo

    @property
    def parametros(self) -> Dict[str, float]:
        return {
            "alpha": self._alpha,
            "beta_heat": self._beta_heat,
            "beta_cool": self._beta_cool,
            "atraso_heat_s": self.atraso_heat_s,
            "atraso_cool_s": self.atraso_cool_s,
            "temp_ambiente": self.temp_ambiente,
            "ruido": self.ruido,
            "dt": self.dt,
        }

    def semear(self, semente: Optional[int]) -> None:
        if semente is not None:
            self._rng = np.random.default_rng(int(semente))

    def reset(self) -> float:
        if self.randomizar:
            self._alpha = float(self._rng.uniform(*self.alpha_faixa))
            self._beta_heat = self.beta_heat_nominal * float(self._rng.uniform(0.9, 1.1))
            self._beta_cool = self.beta_cool_nominal * float(self._rng.uniform(0.9, 1.1))
            inicio = self.temp_ambiente + float(self._rng.uniform(-0.5, 0.5))
        else:
            self._alpha = self.alpha_nominal
            self._beta_heat = self.beta_heat_nominal
            self._beta_cool = self.beta_cool_nominal
            inicio = self.temp_ambiente
        tamanho = max(self._passos_heat, self._passos_cool) + 1
        self._hist_u = deque([0.0] * tamanho, maxlen=tamanho)
        self._temp = inicio
        self._tempo = 0.0
        self.emergencia = False
        self.motivo_emergencia = ""
        return self._medir()

    def _medir(self) -> float:
        if self.resolucao > 0.0:
            return float(round(self._temp / self.resolucao) * self.resolucao)
        return float(self._temp)

    def step(self, u: float, dt: Optional[float] = None) -> Tuple[float, bool]:
        passo = float(dt) if dt else self.dt
        u = float_seguro(u, 0.0, -1.0, 1.0)
        self._hist_u.append(u)
        u_aquec = max(0.0, self._hist_u[-1 - self._passos_heat])
        u_resf = min(0.0, self._hist_u[-1 - self._passos_cool])
        dT = (
            self._beta_heat * u_aquec
            + self._beta_cool * u_resf
            - self._alpha * (self._temp - self.temp_ambiente)
            + float(self._rng.normal(0.0, self.ruido))
        )
        self._temp += passo * dT
        self._tempo += passo
        if self._temp >= self.temp_emergencia:
            self.emergencia = True
            self.motivo_emergencia = "overtemp"
        return self._medir(), False

    def close(self) -> None:
        return None


# ======================================================================
# Ambiente
# ======================================================================
class TermocicladorEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        planta: Any,
        perfil: Optional[List[Etapa]] = None,
        dt: float = 1.0,
        filtro_mediano: int = 3,
        recompensa: str = "simples",
        ciclos_range: Optional[Tuple[int, int]] = None,
        tolerancias: Optional[Tuple[float, float, float]] = None,
        params_recompensa: Optional[ParametrosLab] = None,
        tamanho_buffer: int = TAMANHO_BUFFER_U,
    ) -> None:
        super().__init__()
        self.n_buf = int(tamanho_buffer)       # passos de histórico de comando na observação (padrão: 13)
        if recompensa == "final":        # apelido de "lab" com os pesos finais
            recompensa = "lab"
            params_recompensa = PARAMETROS_FINAIS if params_recompensa is None else params_recompensa
        self.params_recompensa = params_recompensa if params_recompensa is not None else ParametrosLab()
        self._desde_virada_s = 1e9      # segundos desde a última virada de alvo (usado por mascara_s da recompensa)
        if recompensa not in ("simples", "treino", "lab"):
            raise ValueError("recompensa deve ser 'simples', 'treino', 'lab' ou 'final'")
        self.planta = planta
        # `tolerancias` vale quando o perfil NÃO é passado e quando o nº de ciclos é sorteado (ciclos_range).
        # Se você passar um `perfil` pronto, as tolerâncias dele é que valem.
        self.perfil = perfil if perfil else perfil_pcr(2, tolerancias)
        self.dt = float(dt)
        self.filtro_mediano = max(1, int(filtro_mediano))   # 1 = sem filtro
        self.recompensa_modo = recompensa
        self.ciclos_range = ciclos_range
        self.tolerancias = tolerancias           # usadas ao sortear o nº de ciclos (ciclos_range)
        self._pacote_vis: Any = 25.0             # último pacote de telemetria recebido (temperatura [+ extras])
        self._extras_vis: Tuple[float, ...] = ()  # extras do pacote (vazio no ambiente padrão)
        self.rede: Any = None            # fila de rede do sensor (só em treino com PlantaComRede)
        self._temp_vis = 25.0            # temperatura que a IA enxerga (== temp_atual sem rede)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(6 + self.n_buf,), dtype=np.float32)

        # Estado público (lido por políticas externas e pelo ShieldedEnv)
        self.temp_atual = 25.0
        self.setpoint_atual = float(self.perfil[0].setpoint)
        self.dt_efetivo = self.dt
        self.fase = 0

        self._hist: Deque[float] = deque([25.0] * 3, maxlen=3)
        self._buf_sensor: Deque[float] = deque([25.0] * self.filtro_mediano, maxlen=self.filtro_mediano)
        self.temp_bruta = 25.0
        self._u_buf: Deque[float] = deque([0.0] * self.n_buf, maxlen=self.n_buf)
        self._u_anterior = 0.0
        self._passo = 0
        self._tempo_anterior = 0.0
        self._tempo_fase = 0.0
        self._passos_fase = 0
        self._tempo_hold = 0.0
        self._fases_concluidas = 0

    def _extras_telemetria(self) -> Tuple[float, ...]:
        """Gancho: grandezas extras que a telemetria da bancada devolve junto com a temperatura
        (por exemplo, a potência da ponte H e o estado do cooler). Vazio no ambiente padrão."""
        return ()

    def _registrar_extras(self) -> None:
        """Gancho: chamado depois que a telemetria do passo chegou (`self._extras_vis`), antes de montar a observação."""
        return None

    # ------------------------------------------------------------------
    @property
    def etapa(self) -> Etapa:
        return self.perfil[min(self.fase, len(self.perfil) - 1)]

    def _observacao(self) -> np.ndarray:
        t, t1, t2 = self._hist[-1], self._hist[-2], self._hist[-3]
        sp = self.setpoint_atual
        vel = t - t1   # diferença entre duas leituras (igual ao treino; não divide por dt)
        base = [t / 100.0, t1 / 100.0, t2 / 100.0, (sp - t) / 50.0, sp / 100.0, vel / 2.0]
        arr = np.asarray(base + list(self._u_buf), dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
        return np.clip(arr, -3.0, 3.0).astype(np.float32)

    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.planta.semear(seed)
        if self.ciclos_range is not None:
            baixo, alto = int(self.ciclos_range[0]), int(self.ciclos_range[1])
            self.perfil = perfil_pcr(int(self.np_random.integers(baixo, alto + 1)), self.tolerancias)
        temp = float_seguro(self.planta.reset(), 25.0)
        self.rede = getattr(self.planta, "rede", None)
        self._temp_vis = temp
        self._pacote_vis = temp
        self._extras_vis = ()
        self._desde_virada_s = 1e9

        self.temp_atual = temp
        self._hist = deque([temp] * 3, maxlen=3)
        self._buf_sensor = deque([temp] * self.filtro_mediano, maxlen=self.filtro_mediano)
        self.temp_bruta = temp
        self._u_buf = deque([0.0] * self.n_buf, maxlen=self.n_buf)
        self._u_anterior = 0.0
        self._passo = 0
        self._tempo_anterior = float(self.planta.tempo)
        self._tempo_fase = 0.0
        self._passos_fase = 0
        self._tempo_hold = 0.0
        self._fases_concluidas = 0
        self.fase = 0
        self.dt_efetivo = self.dt
        self.setpoint_atual = float(self.perfil[0].setpoint)

        if bool(getattr(self.planta, "inicio_quente", False)) and len(self.perfil) > 2:
            # Início quente: pula a estabilização e a desnaturação; começa no anelamento a 95 °C.
            u0 = float(getattr(self.planta, "u_inicial", 0.0))
            self.fase = 2
            self.setpoint_atual = float(self.perfil[2].setpoint)
            self._u_buf = deque([u0] * self.n_buf, maxlen=self.n_buf)
            self._u_anterior = u0

        info = {
            "temp_real": self.temp_atual,
            "setpoint": self.setpoint_atual,
            "fase": self.fase,
            "cenario_rede": getattr(self.planta, "cenario", "A"),
        }
        return self._observacao(), info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        acao = np.asarray(action, dtype=np.float64).reshape(-1)
        u = float_seguro(acao[0] if acao.size > 0 else 0.0, 0.0, -1.0, 1.0)

        etapa = self.etapa
        sp = float(etapa.setpoint)
        temp_anterior = self.temp_atual

        temp_medida, glitch = self.planta.step(u, self.dt)
        tempo = float(self.planta.tempo)
        self.dt_efetivo = max(tempo - self._tempo_anterior, 1.0e-3)
        self._tempo_anterior = tempo

        # Filtro mediano (descarta picos isolados do DS18B20): o modelo vê a mediana.
        self.temp_bruta = float_seguro(temp_medida, self._hist[-1])
        self._buf_sensor.append(self.temp_bruta)
        valores = list(self._buf_sensor)
        mediana = float(np.median(valores))
        glitch_filtro = bool(
            self.temp_bruta in (max(valores), min(valores)) and abs(self.temp_bruta - mediana) > LIMITE_GLITCH_C
        )
        self.temp_atual = mediana
        extras = self._extras_telemetria()
        if self.rede is not None:
            # Treino com rede ruim: a IA enxerga a leitura depois da fila do sensor (HOLD se atrasou/perdeu).
            # Os extras (se houver) viajam NO MESMO pacote que a temperatura.
            passo_rede = self._passo + 1
            pacote = (self.temp_atual,) + extras if extras else self.temp_atual
            self.rede.enviar_sensor(passo_rede, pacote)
            self._pacote_vis, _ = self.rede.receber_sensor(passo_rede, self._pacote_vis)
            if extras:
                self._temp_vis, self._extras_vis = float(self._pacote_vis[0]), tuple(self._pacote_vis[1:])
            else:
                self._temp_vis = float(self._pacote_vis)
        else:
            self._temp_vis = self.temp_atual
            self._extras_vis = extras
        self._hist.append(self._temp_vis)
        self._registrar_extras()

        # ---- hold bilateral estrito: sair da janela zera o cronômetro ----
        hold_antes = self._tempo_hold
        erro = abs(sp - self.temp_atual)
        dentro = erro <= etapa.tolerancia
        self._tempo_fase += self.dt_efetivo
        self._passos_fase += 1
        if etapa.fixa:
            self._tempo_hold = 0.0
            fase_concluida = self._passos_fase >= int(etapa.hold_s)
        else:
            self._tempo_hold = self._tempo_hold + self.dt_efetivo if dentro else 0.0
            fase_concluida = self._tempo_hold >= etapa.hold_s

        hold_depois = self._tempo_hold          # antes de a fase avançar (o avanço zera o cronômetro)

        # ---- recompensa ----
        if self.recompensa_modo == "lab":
            recompensa = 0.0                    # calculada abaixo, depois de saber se a fase fechou / houve timeout
        elif self.recompensa_modo == "treino":
            recompensa = self._recompensa_treino(
                sp - self.temp_atual, self.temp_atual, u, self._u_anterior, self.temp_atual - temp_anterior
            )
        else:
            recompensa = -min(erro, 30.0) / 10.0
            if dentro:
                recompensa += 0.5
            recompensa -= 0.05 * abs(u - self._u_anterior)
            if fase_concluida:
                recompensa += 5.0
            recompensa = float_seguro(recompensa, 0.0, -100.0, 100.0)

        emergencia = bool(getattr(self.planta, "emergencia", False))
        terminado = emergencia
        truncado = False
        sucesso = False
        timeout = False

        info: Dict[str, Any] = {
            "passo": self._passo + 1,
            "timestamp_s": float_seguro(tempo),
            "temp_real": self.temp_atual,
            "temp_bruta": self.temp_bruta,
            "setpoint": sp,
            "tolerancia": etapa.tolerancia,
            "fase": self.fase,
            "fase_nome": etapa.nome,
            "tempo_hold_s": self._tempo_hold,
            "u_aplicado": u,
            "glitch_descartado": int(bool(glitch) or glitch_filtro),
            "emergencia": int(emergencia),
            "cenario_rede": getattr(self.planta, "cenario", "A"),
            "temp_visualizada": self._temp_vis,
        }

        if fase_concluida:
            self._fases_concluidas += 1
            if self.fase + 1 >= len(self.perfil):
                sucesso = True
                terminado = True
            else:
                self.fase += 1
                self._tempo_fase = 0.0
                self._passos_fase = 0
                self._tempo_hold = 0.0
                self.setpoint_atual = float(self.perfil[self.fase].setpoint)
        elif (not etapa.fixa) and self._tempo_fase >= etapa.tempo_max_s:
            # Fases de duração fixa (estabilização) são contadas só em PASSOS: o
            # relógio não pode abortá-las (a 1ª inferência do PPO atrasa o 1º passo).
            timeout = True
            truncado = True
            if self.recompensa_modo == "treino":
                recompensa -= 50.0

        if self.recompensa_modo == "lab":
            self._desde_virada_s += self.dt_efetivo
            salto = abs(self.setpoint_atual - sp) if fase_concluida else 0.0
            recompensa = recompensa_lab(
                self.params_recompensa, sp - self.temp_atual, self.temp_atual, u, self._u_anterior,
                self.temp_atual - temp_anterior, hold_antes, hold_depois, bool(fase_concluida), salto,
                self._desde_virada_s, bool(timeout), self._recompensa_treino,
                tol=0.0 if etapa.fixa else float(etapa.tolerancia),
            )
            if fase_concluida:
                self._desde_virada_s = 0.0
        info["sucesso"] = int(sucesso)
        info["timeout"] = int(timeout)
        info["fases_concluidas"] = self._fases_concluidas

        self._u_buf.append(u)
        self._u_anterior = u
        self._passo += 1
        return self._observacao(), recompensa, terminado, truncado, info

    @staticmethod
    def _recompensa_treino(
        erro: float, temp: float, u_cmd: float, u_anterior: float, velocidade: float, temp_max: float = 98.0
    ) -> float:
        """`reward_fn` do ambiente de treino original (portada literalmente).

        erro = alvo - temperatura (erro < 0: acima do alvo). `u_cmd` é o comando que chegou ao
        ambiente (depois do shield), `u_anterior` o comando do passo anterior e `velocidade` a
        diferença entre as duas últimas temperaturas reais (filtradas).
        """
        erro_abs = abs(erro)
        reward = -(erro_abs ** 2)

        if erro_abs <= 1.0:
            reward += 3.0
            if erro_abs <= 0.3:
                reward += 2.0

        if erro < 0.0 and u_cmd > 0.0:          # acima do alvo e ainda aquecendo
            reward -= 10.0 * u_cmd * (-erro)
        elif erro > 0.0 and u_cmd < 0.0:        # abaixo do alvo e ainda resfriando
            reward -= 10.0 * abs(u_cmd) * erro

        reward -= 0.35 * abs(u_cmd - u_anterior)

        # Frenagem antecipada, assimétrica (resfriamento tem tempo morto maior)
        limiar_frenagem = 12.0 if erro < 0 else 5.0
        if erro_abs <= limiar_frenagem:
            reward -= 10.0 * (velocidade ** 2)

        if temp > temp_max:
            reward -= 50.0
        return float(reward)

    def close(self) -> None:
        try:
            self.planta.close()
        except Exception:
            pass


# ======================================================================
# Suavização da ação (filtro usado no treino do PPO)
# ======================================================================
class SuavizacaoAcao(gym.Wrapper):
    """Média móvel das últimas `janela` ações da política (3 no treino original).

    Deve ser o wrapper MAIS EXTERNO (por fora do ShieldedEnv): a política
    entrega a ação bruta, ela é suavizada e só então passa pelo shield. A `info`
    devolvida traz u_politica / u_suavizado e sobrescreve `u_agente` com a saída
    bruta do modelo (o que ele realmente pediu).
    """

    def __init__(self, env: gym.Env, janela: int = 3) -> None:
        super().__init__(env)
        if janela < 1:
            raise ValueError("janela deve ser >= 1")
        self.janela = int(janela)
        self._historico: List[float] = []

    def reset(self, **kwargs: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._historico = []
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        acao = np.asarray(action, dtype=np.float64).reshape(-1)
        u_bruto = float_seguro(acao[0] if acao.size > 0 else 0.0, 0.0, -1.0, 1.0)
        self._historico.append(u_bruto)
        if len(self._historico) > self.janela:
            self._historico.pop(0)
        u_suave = sum(self._historico) / len(self._historico)

        obs, recompensa, terminado, truncado, info = self.env.step(
            np.array([u_suave], dtype=np.float32)
        )
        info = dict(info)
        info["u_politica"] = u_bruto
        info["u_suavizado"] = u_suave
        info["u_agente"] = u_bruto
        return obs, recompensa, terminado, truncado, info
