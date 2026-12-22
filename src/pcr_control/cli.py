"""CLI unificada do pcr_control.

    PYTHONPATH=src python -m pcr_control.cli simular  --controlador pid --ciclos 2 --shield completo
    PYTHONPATH=src python -m pcr_control.cli simular  --controlador ppo --modelo modelos/ppo.zip
    PYTHONPATH=src python -m pcr_control.cli executar --porta COM3 --controlador pid --ciclos 2
    PYTHONPATH=src python -m pcr_control.cli plotar   --csv logs/simular/<timestamp>/data.csv

Cada execução grava logs/<modo>/<timestamp>/data.csv e meta.json.
O `stable_baselines3` (e portanto o PyTorch) só é importado quando
`--controlador ppo` é usado: o PID roda normalmente sem Torch instalado.
"""

from __future__ import annotations

import argparse
import csv
import signal
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

# Permite `python src/pcr_control/cli.py ...` (execução direta como script).
if __package__ in (None, ""):
    _SRC = Path(__file__).resolve().parents[1]
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))

import numpy as np

from pcr_control import __version__, float_seguro
from pcr_control.config import definir_config, descrever_config, obter_config, resolver_tolerancias
from pcr_control.obs3var import OBS_3VAR, OBS_3VAR_FASE, criar_env_3var_1acao, criar_env_3var_2acoes
from pcr_control.integral import AcaoIntegral
from pcr_control.pid import PIDController
from pcr_control.planta_bancada import PlantaComRede
from pcr_control.safety_shield import SafetyShield, ShieldedEnv
from pcr_control.serial_backend import SerialBackend
from pcr_control.termociclador_env import (
    PlantaFOPDT,
    SuavizacaoAcao,
    TermocicladorEnv,
    fan_automatico,
    perfil_pcr,
)

if TYPE_CHECKING:  # somente para tipagem: não importa Torch em tempo de execução
    from stable_baselines3 import PPO  # pyright: ignore[reportMissingImports]

OBS_ESPERADA = (19,)
OBS_ACEITAS = ((19,), (OBS_3VAR,), (OBS_3VAR_FASE,))        # 19 = 1 variável; 24 = 3 variáveis (19 + potência aplicada e cooler); 25 = 24 + tempo na fase
ACAO_ESPERADA = (1,)
COMBINACOES_MODELO = {((19,), (1,)), ((OBS_3VAR,), (1,)), ((OBS_3VAR,), (2,)), ((OBS_3VAR_FASE,), (1,))}    # (observação, ação): 1 variável / 3 variáveis 1 ação / 3 variáveis 2 ações

COLUNAS_CSV: List[str] = [
    "passo",
    "horario",
    "timestamp_s",
    "temp_real",
    "setpoint",
    "u_peltier_agente",
    "u_fan_agente",
    "u_peltier_aplicado",
    "u_fan_aplicado",
    "u_agente",
    "u_aplicado",
    "shield_interveio",
    "shield_motivo",
    "recompensa",
    "glitch_descartado",
    "temp_visualizada",
    "rede_cenario",
    "u_integral",
    "u_hw",             # ECO do firmware: potência que o ESP32 realmente aplicou na ponte H (-9 = sem eco: firmware antigo ou simulação)
    "fan_hw",           # ECO do firmware: estado do pino do cooler, 0 ou 1 (-1 = sem eco)
    "tempo_hold_s",     # contador do hold (s) neste passo: 0 = fora da faixa ou ainda não entrou; permite medir o erro DURANTE o hold depois
    "fase",             # nome da fase do protocolo neste passo
]


# ======================================================================
# CSV sanitizado
# ======================================================================
def _texto_seguro(valor: Any, padrao: str = "nenhum") -> str:
    if valor is None:
        return padrao
    if isinstance(valor, float) and not math.isfinite(valor):
        return padrao
    texto = str(valor).replace("\r", " ").replace("\n", " ").strip()
    if texto == "" or texto.lower() in {"nan", "none", "null", "inf", "-inf"}:
        return padrao
    return texto


def criar_backend(args: Any) -> Any:
    """Serial (padrão, cabo USB) ou UDP (Wi-Fi), conforme --transporte."""
    if getattr(args, "transporte", "serial") == "udp":
        if not getattr(args, "ip", None):
            raise SystemExit("[ERRO] --transporte udp exige --ip <endereço IP do ESP32>.")
        from pcr_control.udp_backend import UdpBackend
        b = UdpBackend(ip=args.ip, porta_esp=args.porta_udp, porta_local=args.porta_local_udp, periodo=1.0)
    else:
        b = SerialBackend(porta=args.porta, baud=args.baud, periodo=1.0)
    b.escala_aquecimento = float(getattr(args, "escala_aquecimento", 1.0))
    b.escala_resfriamento = float(getattr(args, "escala_resfriamento", 1.0))
    return b


def _linha_csv(info: Dict[str, Any], recompensa: Any, passo: int) -> Dict[str, Any]:
    agora = datetime.now()
    u_agente = float_seguro(info.get("u_agente", info.get("u_aplicado")), 0.0, -1.0, 1.0)
    u_aplicado = float_seguro(info.get("u_aplicado"), 0.0, -1.0, 1.0)
    return {
        "passo": int(float_seguro(info.get("passo"), passo)),
        "horario": agora.strftime("%H:%M:%S.") + f"{agora.microsecond // 1000:03d}",
        "timestamp_s": round(float_seguro(info.get("timestamp_s")), 6),
        "temp_real": round(float_seguro(info.get("temp_real")), 6),
        "setpoint": round(float_seguro(info.get("setpoint")), 6),
        "u_peltier_agente": round(u_agente, 6),
        "u_fan_agente": float_seguro(info["fan_agente"], 0.0, 0.0, 1.0) if "fan_agente" in info else fan_automatico(u_agente),
        "u_peltier_aplicado": round(u_aplicado, 6),
        "u_fan_aplicado": float_seguro(info["fan_aplicado"], 0.0, 0.0, 1.0) if "fan_aplicado" in info else fan_automatico(u_aplicado),
        "u_agente": round(u_agente, 6),
        "u_aplicado": round(u_aplicado, 6),
        "shield_interveio": int(float_seguro(info.get("shield_interveio"), 0.0)),
        "shield_motivo": _texto_seguro(info.get("shield_motivo")),
        "recompensa": round(float_seguro(recompensa), 6),
        "glitch_descartado": int(float_seguro(info.get("glitch_descartado"), 0.0)),
        # temperatura que o CONTROLADOR enxergou (depois da fila de rede; igual a temp_real sem rede)
        "temp_visualizada": round(float_seguro(info.get("temp_visualizada", info.get("temp_real"))), 6),
        "rede_cenario": _texto_seguro(info.get("cenario_rede"), "A"),
        # termo da ação integral somado à saída do PPO neste passo (0 quando --integral não é usado)
        "u_integral": round(float_seguro(info.get("u_integral"), 0.0, -1.0, 1.0), 6),
        "u_hw": round(float_seguro(info.get("u_hw"), -9.0, -9.0, 1.0), 6),
        "fan_hw": round(float_seguro(info.get("fan_hw"), -1.0, -1.0, 1.0), 3),
        "tempo_hold_s": round(float_seguro(info.get("tempo_hold_s"), 0.0), 3),
        "fase": _texto_seguro(info.get("fase_nome"), ""),
    }


class RegistroCsv:
    def __init__(self, caminho: Path) -> None:
        self.caminho = caminho
        self._arquivo = open(caminho, "w", newline="", encoding="utf-8")
        self._escritor = csv.DictWriter(self._arquivo, fieldnames=COLUNAS_CSV)
        self._escritor.writeheader()
        self._arquivo.flush()
        self._contador = 0

    def escrever(self, info: Dict[str, Any], recompensa: Any) -> None:
        self._contador += 1
        self._escritor.writerow(_linha_csv(info, recompensa, self._contador))
        self._arquivo.flush()

    def fechar(self) -> None:
        if not self._arquivo.closed:
            self._arquivo.flush()
            self._arquivo.close()


def verificar_csv(caminho: Path) -> Tuple[bool, List[str]]:
    """Audita o CSV: colunas obrigatórias, células vazias, NaN, Inf e None."""
    problemas: List[str] = []
    if not caminho.exists():
        return False, [f"arquivo inexistente: {caminho}"]
    proibidos = {"", "nan", "inf", "-inf", "+inf", "none", "null"}
    with open(caminho, "r", newline="", encoding="utf-8") as f:
        leitor = csv.reader(f)
        try:
            cabecalho = next(leitor)
        except StopIteration:
            return False, ["arquivo vazio"]
        faltando = [c for c in COLUNAS_CSV if c not in cabecalho]
        if faltando:
            problemas.append(f"colunas ausentes: {faltando}")
        linhas = 0
        for numero, linha in enumerate(leitor, start=2):
            linhas += 1
            if len(linha) != len(cabecalho):
                problemas.append(f"linha {numero}: número de colunas inconsistente")
                continue
            for nome, celula in zip(cabecalho, linha):
                if celula.strip().lower() in proibidos:
                    problemas.append(f"linha {numero}, coluna '{nome}': valor inválido '{celula}'")
        if linhas == 0:
            problemas.append("nenhuma linha de dados")
    return len(problemas) == 0, problemas[:50]


# ======================================================================
# Políticas
# ======================================================================
class PoliticaPID:
    """Adapta o PID à interface de política (obs -> ação de 1 elemento)."""

    def __init__(self, env: Any, pid: PIDController) -> None:
        self.env = env
        self.pid = pid

    def reset(self) -> None:
        self.pid.reset()

    def __call__(self, _obs: Any = None) -> np.ndarray:
        base = self.env.unwrapped
        # Com rede ruim (--rede B), o PID enxerga a MESMA leitura que a IA: depois da fila do sensor
        # (atraso/perda/HOLD). Sem rede, essa leitura é igual a temp_atual.
        temperatura = getattr(base, "_temp_vis", base.temp_atual)
        u = self.pid.calcular(temperatura, base.setpoint_atual, base.dt_efetivo)
        return np.array([u], dtype=np.float32)


class PoliticaPPO:
    def __init__(self, modelo: "PPO", env: Any = None, integral: Optional[AcaoIntegral] = None) -> None:
        self.modelo = modelo
        self.env = env
        self.integral = integral
        self.n_acoes = int(modelo.action_space.shape[0])          # 1 = Peltier; 2 = [Peltier, cooler]
        if self.n_acoes != 1 and integral is not None:
            raise SystemExit("A ação integral só vale para modelos de 1 ação.")
        self.u_integral = 0.0
        # Aquecimento: a PRIMEIRA inferência do PyTorch pode levar mais de 1 s. Fazemos
        # uma inferência descartável agora, para não atrasar o primeiro passo na bancada.
        self.modelo.predict(np.zeros(tuple(modelo.observation_space.shape), dtype=np.float32), deterministic=True)

    def reset(self) -> None:
        self.u_integral = 0.0
        if self.integral is not None:
            self.integral.reset()

    def __call__(self, obs: Any) -> np.ndarray:
        acao, _ = self.modelo.predict(obs, deterministic=True)
        acao = np.asarray(acao, dtype=np.float32).reshape(-1)[:self.n_acoes]
        if self.integral is not None:
            dt = float(getattr(self.env.unwrapped, "dt_efetivo", 1.0)) if self.env is not None else 1.0
            u = self.integral.aplicar(float(acao[0]), obs, dt)
            self.u_integral = self.integral.termo
            acao = np.array([u], dtype=np.float32)
        return acao


def carregar_ppo(caminho: str) -> "PPO":
    """Carrega o .zip e valida a combinação observação/ação: (19, 1), (24, 1) ou (24, 2)."""
    try:
        from stable_baselines3 import PPO  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise SystemExit(
            "O controlador 'ppo' requer stable-baselines3 e torch "
            "(pip install stable-baselines3 torch). O controlador 'pid' não precisa deles."
        ) from exc
    arquivo = Path(caminho)
    if not arquivo.exists():
        raise SystemExit(f"Modelo não encontrado: {arquivo}")
    modelo = PPO.load(str(arquivo), device="cpu")
    obs = tuple(modelo.observation_space.shape)
    acao = tuple(modelo.action_space.shape)
    print(f"[modelo] observation_space={obs} action_space={acao}")
    print(
        f"[modelo] limites da observação: [{float(modelo.observation_space.low[0])}, "
        f"{float(modelo.observation_space.high[0])}] | "
        f"limites da ação: [{float(modelo.action_space.low[0])}, {float(modelo.action_space.high[0])}]"
    )
    if (obs, acao) not in COMBINACOES_MODELO:
        raise SystemExit(
            f"Modelo incompatível: aceito observation/action (19,)/(1,), ({OBS_3VAR},)/(1,), ({OBS_3VAR},)/(2,) ou ({OBS_3VAR_FASE},)/(1,); "
            f"recebido {obs} e {acao}. Execução abortada."
        )
    return modelo


# ======================================================================
# Métricas
# ======================================================================
class Acumulador:
    def __init__(self, temp_inicial: float) -> None:
        self.erros: List[float] = []
        self.erros_regime: List[float] = []
        self.erros_hold: List[float] = []          # erro (T - alvo) nos passos em que o cronômetro do hold estava contando (> 0 s)
        self.sobressinais: List[float] = []
        self.dentro_tol: List[float] = []
        self.recompensa_total = 0.0
        self.intervencoes = 0
        self.glitches = 0
        self.glitches_suspeitos = 0     # glitches FORA da faixa de 84 a 86 °C (perto de 85,0 °C o validador descarta a leitura de propósito: é código de falha do DS18B20)
        self.passos = 0
        self.tempo = 0.0
        self.sucesso = 0
        self.fases = 0
        self.emergencia = 0
        self._sp_anterior: Optional[float] = None
        self._sentido = 1.0
        self._alcancou = False
        self._temp_ref = temp_inicial

    def atualizar(self, info: Dict[str, Any], recompensa: float) -> None:
        self.passos += 1
        self.recompensa_total += float_seguro(recompensa)
        temp = float_seguro(info.get("temp_real"))
        sp = float_seguro(info.get("setpoint"))
        erro = temp - sp
        self.erros.append(erro)
        self.dentro_tol.append(1.0 if abs(erro) <= float_seguro(info.get("tolerancia"), 1.0) else 0.0)
        # Sobressinal real: só conta depois que a temperatura cruzou o novo setpoint.
        if self._sp_anterior is None or abs(sp - self._sp_anterior) > 1.0e-9:
            referencia = self._temp_ref if self._sp_anterior is None else self._sp_anterior
            self._sentido = 1.0 if sp >= referencia else -1.0
            self._alcancou = False
        self._sp_anterior = sp
        if self._sentido * erro >= 0.0:
            self._alcancou = True
        if self._alcancou:
            self.sobressinais.append(max(0.0, self._sentido * erro))
            self.erros_regime.append(erro)
        if float_seguro(info.get("tempo_hold_s"), 0.0) > 0.0:
            self.erros_hold.append(erro)
        self.intervencoes += int(float_seguro(info.get("shield_interveio"), 0.0))
        _g = int(float_seguro(info.get("glitch_descartado"), 0.0))
        self.glitches += _g
        if _g and not (84.0 <= float_seguro(info.get("temp_real"), 0.0) <= 86.0):
            self.glitches_suspeitos += 1
        self.tempo = float_seguro(info.get("timestamp_s"))
        self.sucesso = int(float_seguro(info.get("sucesso"), 0.0))
        self.fases = int(float_seguro(info.get("fases_concluidas"), 0.0))
        self.emergencia = max(self.emergencia, int(float_seguro(info.get("emergencia"), 0.0)))

    def resultado(self) -> Dict[str, float]:
        e = np.asarray(self.erros if self.erros else [0.0], dtype=np.float64)
        r = np.asarray(self.erros_regime if self.erros_regime else [0.0], dtype=np.float64)
        h = np.asarray(self.erros_hold if self.erros_hold else [0.0], dtype=np.float64)
        return {
            "sucesso": float(self.sucesso),
            "fases_concluidas": float(self.fases),
            "tempo_s": float_seguro(self.tempo),
            "passos": float(self.passos),
            "recompensa_total": float_seguro(self.recompensa_total),
            "rmse": float_seguro(np.sqrt(np.mean(e ** 2))),
            "rmse_regime": float_seguro(np.sqrt(np.mean(r ** 2))),     # só depois de CRUZAR o alvo (0 se nunca cruzou: não é erro nulo)
            "rmse_hold": float_seguro(np.sqrt(np.mean(h ** 2))),       # erro durante o hold (cronômetro contando), em todas as fases
            "vies_hold": float_seguro(np.mean(h)),                     # erro médio com sinal durante o hold (T - alvo): + acima, - abaixo
            "mae": float_seguro(np.mean(np.abs(e))),
            "erro_max": float_seguro(np.max(np.abs(e))),
            "sobressinal_max": float_seguro(max(self.sobressinais) if self.sobressinais else 0.0),
            "pct_dentro_tolerancia": float_seguro(
                100.0 * float(np.mean(self.dentro_tol)) if self.dentro_tol else 0.0
            ),
            "intervencoes_shield": float(self.intervencoes),
            "glitches_descartados": float(self.glitches),
            "glitches_suspeitos": float(self.glitches_suspeitos),
            "emergencia": float(self.emergencia),
        }


# ======================================================================
# Execução
# ======================================================================
def linha_telemetria(info: Dict[str, Any]) -> str:
    """Linha de acompanhamento em tempo real (uma por passo).

    Formato: [HH:MM:SS] Passo 0001 | Fase: ... | Temp: 26.00°C -> Alvo: 25.0°C |
             u_cmd: +0.00 | u_apl: +0.00 | Hold: 0s | cooler: desl.
    Só quando acontece algo, acrescenta ao final: motivo do shield e/ou GLITCH.
    """
    hora = datetime.now().strftime("%H:%M:%S")
    linha = (
        f"[{hora}] Passo {int(float_seguro(info.get('passo'))):04d} | "
        f"Fase: {info.get('fase_nome', '?')} | "
        f"Temp: {float_seguro(info.get('temp_real')):.2f}°C -> "
        f"Alvo: {float_seguro(info.get('setpoint')):.1f}°C | "
        f"u_cmd: {float_seguro(info.get('u_agente', info.get('u_aplicado'))):+.2f} | "
        f"u_apl: {float_seguro(info.get('u_aplicado')):+.2f} | "
        f"Hold: {float_seguro(info.get('tempo_hold_s')):.0f}s"
    )
    if abs(float_seguro(info.get("u_integral"), 0.0)) > 1e-9:
        linha += f" | I {float_seguro(info.get('u_integral')):+.2f}"
    # estado do cooler superior: o MESMO valor gravado em u_fan_aplicado no CSV (o que o PC enviou; o firmware não devolve o estado real)
    fan = float_seguro(info["fan_aplicado"], 0.0, 0.0, 1.0) if "fan_aplicado" in info else fan_automatico(float_seguro(info.get("u_aplicado"), 0.0, -1.0, 1.0))
    linha += f" | cooler: {'LIGADO' if fan >= 0.5 else 'desl.'}"
    if info.get("u_hw") is not None and info.get("fan_hw") is not None:
        linha += f" | ESP32 aplicou: u={float_seguro(info['u_hw']):+.2f} cooler={'LIGADO' if float_seguro(info['fan_hw']) >= 0.5 else 'desl.'}"
    if str(info.get("cenario_rede", "A")) == "B":
        linha += f" | vista: {float_seguro(info.get('temp_visualizada')):.2f}°C [REDE B]"
    if int(float_seguro(info.get("shield_interveio"), 0.0)):
        linha += f" | shield: {_texto_seguro(info.get('shield_motivo'))}"
    if int(float_seguro(info.get("glitch_descartado"), 0.0)):
        linha += " | GLITCH"
    return linha


def _eco_hardware(env: Any) -> Tuple[Optional[float], Optional[float]]:
    """Última potência e estado do cooler que o FIRMWARE disse ter aplicado (procura o backend por baixo da planta com rede)."""
    p = getattr(env.unwrapped, "planta", None)
    for _ in range(4):
        if p is None:
            break
        if hasattr(p, "u_hw"):
            return getattr(p, "u_hw", None), getattr(p, "fan_hw", None)
        p = getattr(p, "planta", None)
    return None, None


def executar_episodio(
    env: Any,
    politica: Any,
    registro: RegistroCsv,
    semente: Optional[int],
    print_cada: int = 1,
) -> Tuple[Dict[str, float], bool]:
    """Roda um episódio completo. Devolve (métricas, interrompido_pelo_usuario)."""
    obs, _ = env.reset(seed=semente)
    if hasattr(politica, "reset"):
        politica.reset()
    acumulador = Acumulador(float_seguro(env.unwrapped.temp_atual, 25.0))
    interrompido = False
    try:
        while True:
            acao = politica(obs)
            obs, recompensa, terminado, truncado, info = env.step(acao)
            info = dict(info)
            if getattr(politica, "n_acoes", 1) == 2:         # modelo de 2 ações: registra o cooler que a REDE pediu e o que a planta aplicou
                info["fan_agente"] = float(info.get("cooler_pedido", 0.0))
                info["fan_aplicado"] = float(info.get("cooler_aplicado", 0.0))
            info["u_integral"] = float(getattr(politica, "u_integral", 0.0))
            info["u_hw"], info["fan_hw"] = _eco_hardware(env)
            registro.escrever(info, recompensa)
            acumulador.atualizar(info, recompensa)
            if print_cada > 0 and int(info["passo"]) % print_cada == 0:
                print(linha_telemetria(info), flush=True)
            if terminado or truncado:
                break
    except KeyboardInterrupt:
        interrompido = True
        print("\n[aviso] Interrompido pelo usuário.")
    return acumulador.resultado(), interrompido


def _criar_diretorio_logs(base: str, modo: str, sufixo: str = "") -> Path:
    carimbo = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{sufixo}" if sufixo else "")
    pasta = Path(base) / modo / carimbo
    contador = 1
    while pasta.exists():
        pasta = Path(base) / modo / f"{carimbo}_{contador}"
        contador += 1
    pasta.mkdir(parents=True, exist_ok=False)
    return pasta


def _hash_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _salvar_meta(caminho: Path, meta: Dict[str, Any]) -> None:
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)


def _imprimir_resultado(metricas: Dict[str, float], ok_csv: bool, pasta: Path) -> None:
    print("\n=== Resultado ===")
    for chave, valor in metricas.items():
        print(f"  {chave:24s}: {valor:.4f}")
    print(f"  {'csv_integro':24s}: {'OK (sem NaN/nulos)' if ok_csv else 'FALHOU'}")
    print(f"  {'logs':24s}: {pasta}")


def rodar(args: argparse.Namespace, modo: str) -> int:
    """Fluxo comum de `simular` e `executar`."""
    if args.integral and args.controlador != "ppo":
        raise SystemExit("--integral só vale com --controlador ppo (o PID já tem o seu termo integral, --ki).")
    try:
        tolerancias = resolver_tolerancias(args.tolerancias)      # nome (finais), 'perfil' ou três números 'd,a,e'; os nomes vêm do config.yaml
    except ValueError as exc:
        raise SystemExit(f"[ERRO] {exc}")
    _rede = obter_config()["rede_simulada"]                       # padrões da rede B: config.yaml (a linha de comando tem prioridade)
    if args.rede_atraso_min is None:
        args.rede_atraso_min = float(_rede["atraso_min_s"])
    if args.rede_atraso_max is None:
        args.rede_atraso_max = float(_rede["atraso_max_s"])
    if args.rede_perda is None:
        args.rede_perda = float(_rede["prob_perda"])
    # o nome da pasta já diz o ensaio: hora, rótulo (se houver), controlador, rede e semente
    sufixo = "_".join(x for x in (_nome_seguro(args.rotulo) if getattr(args, "rotulo", None) else "", str(args.controlador), f"rede{args.rede}", f"s{args.semente}") if x)
    pasta = _criar_diretorio_logs(args.logs_dir, modo, sufixo)
    csv_path = pasta / "data.csv"
    meta_path = pasta / "meta.json"

    # --- política (valida o modelo ANTES de abrir porta serial/arquivos de log) ---
    modelo_info: Optional[Dict[str, Any]] = None
    modelo_ppo = None
    if args.controlador == "ppo":
        modelo_ppo = carregar_ppo(args.modelo)
        arquivo = Path(args.modelo)
        modelo_info = {
            "caminho": str(arquivo),
            "sha256": _hash_arquivo(arquivo),
            "tamanho_bytes": arquivo.stat().st_size,
        }

    # --- planta ---
    if modo == "simular":
        planta: Any = PlantaFOPDT(
            randomizar=args.randomizar,
            semente=args.semente,
            resolucao=args.resolucao,
        )
    else:
        planta = criar_backend(args)

    if args.rede == "B":
        # Emulação da rede ruim por software (mesmo emulador do treino): vale para a bancada e para a simulação
        planta = PlantaComRede(
            planta,
            p_rede=1.0,
            atraso_min=args.rede_atraso_min,
            atraso_max=args.rede_atraso_max,
            prob_perda=args.rede_perda,
            semente=args.semente,
        )
        print(
            f"[REDE B] atraso {args.rede_atraso_min}-{args.rede_atraso_max} s, perda de pacotes {100 * args.rede_perda:.0f} % "
            f"(emulados por software; semente {args.semente})"
        )

    n_obs_modelo = int(modelo_ppo.observation_space.shape[0]) if modelo_ppo is not None else OBS_ESPERADA[0]
    n_acoes_modelo = int(modelo_ppo.action_space.shape[0]) if modelo_ppo is not None else 1
    if n_acoes_modelo == 2 and args.suavizacao != 1:
        raise SystemExit("[ERRO] modelos de 2 ações só rodam com --suavizacao 1.")
    if n_obs_modelo == OBS_3VAR and n_acoes_modelo == 2:
        # 3 variáveis / 2 ações: a rede comanda a Peltier E o cooler (o PC envia 'f:' ao firmware); a regra automática do firmware fica desligada.
        env: Any = criar_env_3var_2acoes(planta, perfil_pcr(args.ciclos, tolerancias), args.shield, dt=1.0,
                                         filtro_mediano=args.filtro_mediano, semente=args.semente,
                                         cooler_min_s=float(getattr(args, "cooler_min_s", 0.0) or 0.0))
        print("[3 VARIÁVEIS / 2 AÇÕES] observação de 24 números; a rede comanda a Peltier e o cooler (regra do firmware desligada).")
    elif n_obs_modelo == OBS_3VAR_FASE:
        # 3 variáveis + memória de fase / 1 ação: os 24 números de sempre + tempo na fase atual / 600 s (cronômetro do próprio ambiente; zera a cada troca de fase)
        env = criar_env_3var_1acao(planta, perfil_pcr(args.ciclos, tolerancias), args.shield, dt=1.0,
                                   filtro_mediano=args.filtro_mediano, semente=args.semente, obs_modo="19mais3v_fase")
        print("[3 VARIÁVEIS + FASE] observação de 25 números: os 24 de sempre + tempo na fase atual / 600 s (1 ação: Peltier).")
    elif n_obs_modelo == OBS_3VAR:
        # 3 variáveis / 1 ação: os 19 originais + 5 resumos da potência APLICADA pela ponte e do cooler (telemetria). A planta é envolvida pelo
        # emulador (no cenário A sem degradação) só para expor essas duas grandezas; sem isso elas valeriam 0,0 sem aviso.
        env = criar_env_3var_1acao(planta, perfil_pcr(args.ciclos, tolerancias), args.shield, dt=1.0,
                                   filtro_mediano=args.filtro_mediano, semente=args.semente)
        print("[3 VARIÁVEIS] observação de 24 números: 19 originais + potência aplicada pela ponte + estado do cooler (1 ação: Peltier).")
    else:
        env = ShieldedEnv(
            TermocicladorEnv(
                planta,
                perfil=perfil_pcr(args.ciclos, tolerancias),
                dt=1.0,
                filtro_mediano=args.filtro_mediano,
            ),
            SafetyShield(modo=args.shield),
        )
    # Filtro do treino do PPO: média móvel da ação ANTES do shield (só para o PPO).
    janela_suavizacao = args.suavizacao if args.controlador == "ppo" else 1
    if janela_suavizacao > 1:
        env = SuavizacaoAcao(env, janela=janela_suavizacao)
    if args.controlador == "pid":
        pid = PIDController(kp=args.kp, ki=args.ki, kd=args.kd)
        politica: Any = PoliticaPID(env, pid)
    else:
        acao_integral = (
            AcaoIntegral(ki=args.integral_ki, limite=args.integral_limite) if args.integral else None
        )
        if acao_integral is not None:
            print(
                f"[INTEGRAL] ação integral ligada: ki={args.integral_ki}, limite=+-{args.integral_limite} "
                f"(somada à saída do PPO antes do shield)"
            )
            if janela_suavizacao > 1:
                print("[aviso] A ação integral foi validada com --suavizacao 1; com média móvel o termo é suavizado junto.")
        politica = PoliticaPPO(modelo_ppo, env=env, integral=acao_integral)

    meta: Dict[str, Any] = {
        "versao": __version__,
        "modo": modo,
        "controlador": args.controlador,
        "observacao_entradas": n_obs_modelo if args.controlador == "ppo" else None,
        "acoes_modelo": n_acoes_modelo if args.controlador == "ppo" else None,
        "shield": args.shield,
        "suavizacao_janela": janela_suavizacao,
        "filtro_mediano_janela": args.filtro_mediano,
        "ciclos": args.ciclos,
        "semente": args.semente,
        "dt_s": 1.0,
        "iniciado_em": datetime.now().isoformat(timespec="seconds"),
        "linha_de_comando": " ".join(sys.argv),
        "ganhos_pid": {"kp": args.kp, "ki": args.ki, "kd": args.kd} if args.controlador == "pid" else None,
        "integral": {
            "ativo": bool(args.integral),
            "ki": args.integral_ki if args.integral else None,
            "limite": args.integral_limite if args.integral else None,
        },
        "tolerancias": args.tolerancias,
        "tolerancias_valores": list(tolerancias),
        "config_arquivo": descrever_config(),
        "rede": {
            "cenario": args.rede,
            "atraso_min_s": args.rede_atraso_min if args.rede == "B" else None,
            "atraso_max_s": args.rede_atraso_max if args.rede == "B" else None,
            "perda_pacotes": args.rede_perda if args.rede == "B" else None,
        },
        "modelo": modelo_info,
        "porta": getattr(args, "porta", None) if modo == "executar" else None,
        "transporte": getattr(args, "transporte", "serial") if modo == "executar" else None,
        "ip_esp": getattr(args, "ip", None) if modo == "executar" else None,
        "cooler_min_s": float(getattr(args, "cooler_min_s", 0.0) or 0.0),
        "escala_aquecimento": float(getattr(args, "escala_aquecimento", 1.0)),
        "escala_resfriamento": float(getattr(args, "escala_resfriamento", 1.0)),
        "baud": getattr(args, "baud", None) if modo == "executar" else None,
        "randomizar": bool(getattr(args, "randomizar", False)) if modo == "simular" else None,
        "resolucao_sensor_c": getattr(args, "resolucao", None) if modo == "simular" else None,
        "perfil": [vars(e) if hasattr(e, "__dict__") else str(e) for e in perfil_pcr(args.ciclos, tolerancias)],
        "rotulo": getattr(args, "rotulo", None),
        "pasta": pasta.name,
        "status": "em_execucao",
    }
    _salvar_meta(meta_path, meta)
    print(f"[registro] Ensaio {getattr(args, 'rotulo', None) or '(sem rótulo)'} | {args.controlador} | rede {args.rede} | semente {args.semente} | pasta {pasta.name}")
    if modo == "executar":
        _registrar_ensaio(args.logs_dir, meta)       # abre a linha no registro geral JÁ NO COMEÇO

    registro = RegistroCsv(csv_path)
    inicio = time.monotonic()
    metricas: Dict[str, float] = {}
    interrompido = False
    erro: Optional[str] = None
    try:
        metricas, interrompido = executar_episodio(
            env, politica, registro, args.semente, args.print_cada
        )
    except Exception as exc:  # inclui falhas de comunicação serial
        erro = f"{type(exc).__name__}: {exc}"
        print(f"\n[erro] {erro}")
    finally:
        registro.fechar()
        env.close()   # na serial: envia u:0.000 (Peltier desligada) e fecha a porta

    ok_csv, problemas = verificar_csv(csv_path)
    if planta is not None and modo == "simular":
        meta["parametros_planta"] = getattr(planta, "parametros", None)
    meta.update(
        {
            "finalizado_em": datetime.now().isoformat(timespec="seconds"),
            "duracao_real_s": round(time.monotonic() - inicio, 3),
            "interrompido": interrompido,
            "erro": erro,
            "metricas": metricas,
            "csv_integro": ok_csv,
            "problemas_csv": problemas,
            "status": "erro" if erro else ("interrompido" if interrompido else "concluido"),
        }
    )
    _salvar_meta(meta_path, meta)
    if modo == "executar":
        _registrar_ensaio(args.logs_dir, meta)       # fecha a linha no registro geral (status, duração, sucesso)

    if metricas:
        _imprimir_resultado(metricas, ok_csv, pasta)
    else:
        print(f"Logs em: {pasta}")
    return 1 if erro else 0


# ======================================================================
# Plot
# ======================================================================
def plotar(csv_path: str, saida: Optional[str] = None, mostrar: bool = False) -> Path:
    import matplotlib

    if not mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    caminho = Path(csv_path)
    if not caminho.exists():
        raise SystemExit(f"CSV não encontrado: {caminho}")
    with open(caminho, "r", newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if not linhas:
        raise SystemExit("CSV sem dados.")

    def col(nome: str) -> np.ndarray:
        return np.asarray([float_seguro(r.get(nome)) for r in linhas], dtype=np.float64)

    t = col("timestamp_s")
    temp = col("temp_real")
    sp = col("setpoint")
    u_ag = col("u_agente")
    u_ap = col("u_aplicado")
    fan = col("u_fan_aplicado")
    interveio = col("shield_interveio") > 0.5

    fig, eixos = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
    eixos[0].plot(t, temp, label="Temperatura", color="tab:red")
    eixos[0].step(t, sp, where="post", label="Setpoint", color="tab:blue", linestyle="--")
    eixos[0].set_ylabel("°C")
    eixos[0].set_title(f"Termociclador PCR: {caminho.parent.name}")
    eixos[0].legend(loc="best")
    eixos[0].grid(alpha=0.3)

    erro = temp - sp
    eixos[1].plot(t, erro, color="tab:purple")
    eixos[1].axhline(0.0, color="black", linewidth=0.8)
    eixos[1].set_ylabel("Erro (T − sp) [°C]")
    eixos[1].grid(alpha=0.3)

    eixos[2].plot(t, u_ag, label="u agente", color="tab:gray", alpha=0.7)
    eixos[2].plot(t, u_ap, label="u aplicado", color="tab:green")
    eixos[2].step(t, fan * 0.15 - 1.15, where="post", label="cooler superior (on/off)", color="tab:orange")
    eixos[2].axhline(-0.3, color="tab:orange", linestyle=":", linewidth=0.8)
    if interveio.any():
        eixos[2].scatter(t[interveio], u_ap[interveio], s=8, color="tab:red", label="intervenção do shield", zorder=3)
    eixos[2].set_ylabel("Ação u")
    eixos[2].set_xlabel("Tempo [s]")
    eixos[2].set_ylim(-1.25, 1.1)
    eixos[2].legend(loc="best", ncol=2)
    eixos[2].grid(alpha=0.3)

    fig.tight_layout()
    destino = Path(saida) if saida else caminho.with_name("painel.png")
    fig.savefig(destino, dpi=130)
    if mostrar:
        plt.show()
    plt.close(fig)
    print(f"Painel salvo em: {destino}")
    return destino


# ======================================================================
# Caracterização em malha aberta (identificação da planta e do cooler)
# ======================================================================
COLUNAS_CARACTERIZACAO = ["passo", "horario", "timestamp_s", "fase", "temp_real", "u_aplicado", "ventoinha", "glitch_descartado", "u_hw", "fan_hw"]


_CAMPOS_REGISTRO = ["rotulo", "pasta", "inicio", "fim", "controlador", "modelo_ou_ganhos", "rede", "semente", "ciclos", "tolerancias", "shield",
                    "escala_aquec", "escala_resf", "cooler_min_s", "status", "duracao_s", "sucesso", "rmse_hold", "intervencoes_shield"]


def _registrar_ensaio(base: str, meta: Dict[str, Any]) -> None:
    """Mantém logs/REGISTRO_ENSAIOS.csv (';' e vírgula decimal): uma linha por ensaio do 'executar', aberta no INÍCIO e fechada no fim.
    Se a janela fechar no meio, a linha fica com status 'em_execucao'. NUNCA interrompe o ensaio: qualquer erro aqui só gera um aviso."""
    try:
        caminho = Path(base) / "REGISTRO_ENSAIOS.csv"
        linhas: List[Dict[str, str]] = []
        if caminho.exists():
            with open(caminho, encoding="utf-8-sig", newline="") as f:
                linhas = list(csv.DictReader(f, delimiter=";"))
        m = meta.get("metricas") or {}
        g = meta.get("ganhos_pid") or {}
        if meta.get("controlador") == "pid":
            ctrl = f"Kp {g.get('kp')} Ki {g.get('ki')} Kd {g.get('kd')}"
        else:
            ctrl = "SHA " + str(((meta.get("modelo") or {}).get("sha256") or ""))[:8]
        dec = lambda v: "" if v is None else (f"{v:.2f}".replace(".", ",") if isinstance(v, float) else str(v))
        nova = {"rotulo": meta.get("rotulo") or "", "pasta": meta.get("pasta") or "", "inicio": str(meta.get("iniciado_em") or "")[:19].replace("T", " "),
                "fim": str(meta.get("finalizado_em") or "")[:19].replace("T", " "), "controlador": str(meta.get("controlador") or ""), "modelo_ou_ganhos": ctrl,
                "rede": str((meta.get("rede") or {}).get("cenario") or ""), "semente": str(meta.get("semente") or ""), "ciclos": str(meta.get("ciclos") or ""),
                "tolerancias": str(meta.get("tolerancias") or ""), "shield": str(meta.get("shield") or ""), "escala_aquec": dec(meta.get("escala_aquecimento")),
                "escala_resf": dec(meta.get("escala_resfriamento")), "cooler_min_s": dec(meta.get("cooler_min_s")), "status": str(meta.get("status") or ""),
                "duracao_s": dec(m.get("tempo_s")), "sucesso": dec(m.get("sucesso")), "rmse_hold": dec(m.get("rmse_hold")), "intervencoes_shield": dec(m.get("intervencoes_shield"))}
        linhas = [l for l in linhas if l.get("pasta") != nova["pasta"]] + [nova]
        tmp = caminho.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=_CAMPOS_REGISTRO, delimiter=";", lineterminator="\r\n")
            w.writeheader()
            w.writerows({k: l.get(k, "") for k in _CAMPOS_REGISTRO} for l in linhas)
        tmp.replace(caminho)
    except Exception as exc:  # o registro nunca pode atrapalhar o ensaio
        print(f"[aviso] não consegui atualizar logs/REGISTRO_ENSAIOS.csv: {exc}")


def _nome_seguro(texto: str) -> str:
    limpo = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(texto)).strip("_")
    return limpo or "ensaio"


def caracterizar(args: argparse.Namespace, backend: Any = None) -> int:
    """Ensaio em malha aberta: comando FIXO da Peltier (u) e do cooler superior.

    Fases: (opcional) pré-aquecimento com u = +1 e cooler desligado até `--preaquecer`;
    depois o ensaio, com u e cooler constantes, até `--duracao`, `--parar-abaixo` ou
    `--parar-acima`. Mudanças de u respeitam o limite de 0,25 por passo (proteção da ponte H).
    Sempre pára por segurança em `--temp-max` (com u > 0), em 98 °C ou em alarme do firmware.
    """
    fan_forcada: Optional[float] = None if args.ventoinha == "auto" else float(args.ventoinha)
    if args.preaquecer is not None and args.preaquecer >= args.temp_max:
        raise SystemExit("--preaquecer deve ser menor que --temp-max.")

    pasta = _criar_diretorio_logs(args.logs_dir, f"caracterizar/{_nome_seguro(args.tag)}")
    csv_path = pasta / "data.csv"
    meta: Dict[str, Any] = {
        "versao": __version__,
        "tipo": "caracterizacao",
        "tag": args.tag,
        "u": args.u,
        "ventoinha": args.ventoinha,
        "duracao_s": args.duracao,
        "preaquecer_c": args.preaquecer,
        "espera_s": args.espera,
        "parar_abaixo_c": args.parar_abaixo,
        "parar_acima_c": args.parar_acima,
        "temp_max_c": args.temp_max,
        "iniciado_em": datetime.now().isoformat(timespec="seconds"),
        "status": "em_execucao",
    }
    _salvar_meta(pasta / "meta.json", meta)

    if backend is None:
        backend = criar_backend(args)

    arquivo = open(csv_path, "w", newline="", encoding="utf-8")
    escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS_CARACTERIZACAO)
    escritor.writeheader()
    estado = {"passo": 0, "u": 0.0, "glitches": 0, "suspeitos": 0}
    temps: List[float] = []
    tempos: List[float] = []
    motivo_fim = "concluido"
    erro: Optional[str] = None
    temp_inicio_ensaio: Optional[float] = None

    def passo(u_alvo: float, fan: Optional[float], fase: str) -> float:
        delta = max(-0.25, min(0.25, u_alvo - estado["u"]))     # rampa de proteção da ponte H
        estado["u"] += delta
        temp, glitch = backend.step(estado["u"], ventoinha=fan)
        estado["passo"] += 1
        estado["glitches"] += int(bool(glitch))
        if glitch and not (84.0 <= float_seguro(temp, 0.0) <= 86.0):
            estado["suspeitos"] += 1      # fora de 84 a 86 °C: não é a leitura de 85,0 °C (código de falha do DS18B20) descartada de propósito
        fan_estado = int(fan >= 0.5) if fan is not None else int(estado["u"] < -0.3)
        agora = datetime.now()
        escritor.writerow({
            "passo": estado["passo"],
            "horario": agora.strftime("%H:%M:%S.") + f"{agora.microsecond // 1000:03d}",
            "timestamp_s": round(float_seguro(backend.tempo), 3),
            "fase": fase,
            "temp_real": round(float_seguro(temp), 3),
            "u_aplicado": round(float_seguro(estado["u"], 0.0, -1.0, 1.0), 4),
            "ventoinha": fan_estado,
            "glitch_descartado": int(bool(glitch)),
            "u_hw": round(float_seguro(getattr(backend, "u_hw", None), -9.0, -9.0, 1.0), 4),       # eco do firmware (-9 = sem eco)
            "fan_hw": round(float_seguro(getattr(backend, "fan_hw", None), -1.0, -1.0, 1.0), 3),   # eco do firmware (-1 = sem eco)
        })
        arquivo.flush()
        print(
            f"[{agora.strftime('%H:%M:%S')}] Passo {estado['passo']:04d} | Fase: {fase:<15s} | "
            f"Temp: {temp:6.2f}°C | u: {estado['u']:+.2f} | cooler: {fan_estado}"
            + (f" | ESP32 aplicou: u={backend.u_hw:+.2f} cooler={int(backend.fan_hw >= 0.5)}" if getattr(backend, "u_hw", None) is not None and getattr(backend, "fan_hw", None) is not None else "")
            + (" | GLITCH" if glitch else ""),
            flush=True,
        )
        temps.append(float(temp))
        tempos.append(float(backend.tempo))
        return float(temp)

    try:
        temp = backend.reset()
        if args.preaquecer is not None:
            inicio_pre = time.monotonic()
            print(f"Pré-aquecendo até {args.preaquecer:.1f} °C (u = +1, cooler desligado)...")
            while temp < args.preaquecer:
                temp = passo(1.0, 0.0, "preaquecimento")
                if getattr(backend, "emergencia", False) or temp >= 98.0:
                    motivo_fim = "emergencia"
                    raise StopIteration
                if temp >= args.temp_max:
                    break
                if time.monotonic() - inicio_pre > args.max_preaquecimento:
                    print("[aviso] Tempo máximo de pré-aquecimento atingido; seguindo para o ensaio.")
                    break
        if motivo_fim == "concluido" and args.espera > 0:
            print(f"Espera de {args.espera:.0f} s com a Peltier desligada e o cooler superior desligado (estado parado)...")
            inicio_espera = float(backend.tempo)
            while float(backend.tempo) - inicio_espera < args.espera:
                temp = passo(0.0, 0.0, "espera")
                if getattr(backend, "emergencia", False) or temp >= 98.0:
                    motivo_fim = "emergencia"
                    break
        if motivo_fim == "concluido":
            print(f"Iniciando o ensaio: u = {args.u:+.2f}, cooler = {args.ventoinha}, duração máx. {args.duracao:.0f} s")
            inicio = float(backend.tempo)
            temp_inicio_ensaio = float(temp)
            while True:
                temp = passo(args.u, fan_forcada, "ensaio")
                if getattr(backend, "emergencia", False) or temp >= 98.0:
                    motivo_fim = "emergencia"
                    break
                if estado["u"] > 0.0 and temp >= args.temp_max:
                    motivo_fim = "teto_de_seguranca"
                    break
                if args.parar_acima is not None and temp >= args.parar_acima:
                    motivo_fim = "parar_acima"
                    break
                if args.parar_abaixo is not None and temp <= args.parar_abaixo:
                    motivo_fim = "parar_abaixo"
                    break
                if float(backend.tempo) - inicio >= args.duracao:
                    motivo_fim = "duracao"
                    break
    except StopIteration:
        pass
    except KeyboardInterrupt:
        motivo_fim = "interrompido"
        print("\n[aviso] Interrompido pelo usuário.")
    except Exception as exc:
        erro = f"{type(exc).__name__}: {exc}"
        motivo_fim = "erro"
        print(f"\n[erro] {erro}")
    finally:
        arquivo.close()
        backend.close()     # envia u:0.000 (Peltier desligada) e fecha a porta

    resumo: Dict[str, Any] = {"passos": estado["passo"], "motivo_fim": motivo_fim}
    # saúde da telemetria: glitches (leituras descartadas) e passos lentos (sinal de telemetria falhando)
    resumo["glitches_descartados"] = estado["glitches"]
    resumo["glitches_suspeitos"] = estado["suspeitos"]     # os que NÃO são o 85,0 °C: estes merecem atenção
    if len(tempos) >= 2:
        intervalos = np.diff(np.asarray(tempos, dtype=np.float64))
        resumo["maior_intervalo_s"] = round(float(intervalos.max()), 2)
        resumo["passos_acima_de_1_5s"] = int((intervalos > 1.5).sum())
    if len(temps) >= 5:
        n = min(60, len(temps))
        taxa = float(np.polyfit(np.asarray(tempos[-n:]), np.asarray(temps[-n:]), 1)[0])
        resumo.update(
            temp_ao_iniciar_ensaio=temp_inicio_ensaio if temp_inicio_ensaio is not None else temps[0],
            temp_final=temps[-1],
            taxa_final_c_por_s=round(taxa, 4),
        )
    meta.update(
        {
            "finalizado_em": datetime.now().isoformat(timespec="seconds"),
            "resumo": resumo,
            "erro": erro,
            "status": "erro" if erro else ("interrompido" if motivo_fim == "interrompido" else "concluido"),
        }
    )
    _salvar_meta(pasta / "meta.json", meta)

    ok_csv, problemas = verificar_csv_generico(csv_path, COLUNAS_CARACTERIZACAO)
    print("\n=== Resumo do ensaio ===")
    for chave, valor in resumo.items():
        print(f"  {chave:24s}: {valor}")
    print(f"  {'csv_integro':24s}: {'OK (sem NaN/nulos)' if ok_csv else 'FALHOU ' + str(problemas[:3])}")
    print(f"  {'logs':24s}: {pasta}")
    try:
        _grafico_caracterizacao(csv_path)
    except Exception as exc:  # o gráfico é um extra: nunca derruba o ensaio
        print(f"  (gráfico não gerado: {type(exc).__name__})")
    return 1 if erro else 0


def verificar_csv_generico(caminho: Path, colunas: List[str]) -> Tuple[bool, List[str]]:
    problemas: List[str] = []
    proibidos = {"", "nan", "inf", "-inf", "+inf", "none", "null"}
    with open(caminho, "r", newline="", encoding="utf-8") as f:
        leitor = csv.reader(f)
        cabecalho = next(leitor, [])
        faltando = [c for c in colunas if c not in cabecalho]
        if faltando:
            problemas.append(f"colunas ausentes: {faltando}")
        linhas = 0
        for numero, linha in enumerate(leitor, start=2):
            linhas += 1
            for nome, celula in zip(cabecalho, linha):
                if celula.strip().lower() in proibidos:
                    problemas.append(f"linha {numero}, coluna '{nome}': valor inválido '{celula}'")
        if linhas == 0:
            problemas.append("nenhuma linha de dados")
    return len(problemas) == 0, problemas[:20]


def _grafico_caracterizacao(csv_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if len(linhas) < 2:
        return
    t = np.asarray([float(r["timestamp_s"]) for r in linhas])
    T = np.asarray([float(r["temp_real"]) for r in linhas])
    u = np.asarray([float(r["u_aplicado"]) for r in linhas])
    fan = np.asarray([float(r["ventoinha"]) for r in linhas])
    pre = np.asarray([r["fase"] == "preaquecimento" for r in linhas])
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(t, T, color="tab:red")
    if pre.any():
        a1.axvspan(t[pre][0], t[pre][-1], color="gray", alpha=0.15, label="pré-aquecimento")
        a1.legend(loc="best")
    a1.set_ylabel("Temperatura [°C]")
    a1.set_title(f"Caracterização: {csv_path.parent.parent.name}")
    a1.grid(alpha=0.3)
    a2.step(t, u, where="post", label="Peltier u", color="tab:green")
    a2.step(t, fan * 0.15 - 1.15, where="post", label="cooler superior (on/off)", color="tab:orange")
    a2.set_ylim(-1.25, 1.1)
    a2.set_ylabel("Comandos")
    a2.set_xlabel("Tempo [s]")
    a2.legend(loc="best", ncol=2)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    destino = csv_path.with_name("painel_caracterizacao.png")
    fig.savefig(destino, dpi=130)
    plt.close(fig)
    print(f"  {'painel':24s}: {destino}")


# ======================================================================
# Argumentos
# ======================================================================
def _comuns(p: argparse.ArgumentParser) -> None:
    p.add_argument("--controlador", choices=["pid", "ppo"], default="pid")
    p.add_argument("--modelo", default=None, help="Caminho do .zip do PPO (obrigatório com --controlador ppo)")
    p.add_argument("--ciclos", type=int, default=2)
    p.add_argument(
        "--shield",
        choices=["completo", "clamp_only", "treino", "treino_fiel"],
        default="completo",
        help=(
            "completo = preditor da bancada; clamp_only = só corte de 98 °C e limite de variação; "
            "treino = regras do shield original em que o PPO foi treinado + limite de variação estrito; "
            "treino_fiel = igual, com o limite de variação do original (só limita subidas)"
        ),
    )
    p.add_argument(
        "--suavizacao",
        type=int,
        default=3,
        help="Média móvel da ação do PPO, em passos (3 = igual ao treino; 1 = desliga). Não afeta o PID.",
    )
    p.add_argument(
        "--cooler-min-s",
        type=float,
        default=0.0,
        help="Tempo mínimo de permanência do cooler (s): depois de ligar ou desligar, ele só muda de estado de novo após este tempo. "
             "Só para modelos de 2 ações (o PC comanda o cooler). 0 = desligado (padrão, como nos ensaios anteriores).",
    )
    p.add_argument(
        "--escala-aquecimento",
        type=float,
        default=1.0,
        help="MODO DE COMPATIBILIDADE: multiplica por este fator (0 a 1) o comando de aquecimento (u > 0) ENVIADO ao ESP32. Use com uma Peltier mais forte que a "
             "dos treinos (ex.: 0.58). A observação da rede não muda. Padrão 1.0 = sem efeito.",
    )
    p.add_argument(
        "--escala-resfriamento",
        type=float,
        default=1.0,
        help="Idem, para o comando de resfriamento (u < 0). Ex.: 0.75. Padrão 1.0 = sem efeito.",
    )
    p.add_argument(
        "--filtro-mediano",
        type=int,
        default=3,
        help="Janela do filtro mediano da temperatura (3 = igual ao treino; 1 = desliga).",
    )
    p.add_argument(
        "--print-cada",
        type=int,
        default=1,
        help="Imprime uma linha de telemetria a cada N passos (1 = todo passo; 0 = silencioso).",
    )
    p.add_argument("--semente", type=int, default=0,
                   help="Semente do episódio. Com --rede B, a MESMA semente dá o MESMO padrão de atraso/perda de pacotes "
                        "(use a mesma semente para comparar controladores sob a mesma rede)")
    p.add_argument(
        "--rede",
        choices=["A", "B"],
        default="A",
        help="A = comunicação normal (padrão). B = rede ruim emulada por software: o comando e a leitura do sensor "
             "passam por uma fila com atraso de --rede-atraso-min a --rede-atraso-max s e perda de pacotes "
             "(--rede-perda), com HOLD do último valor recebido",
    )
    p.add_argument("--rede-atraso-min", type=float, default=None, help="padrão: config.yaml (rede_simulada)")
    p.add_argument("--rede-atraso-max", type=float, default=None, help="padrão: config.yaml (rede_simulada)")
    p.add_argument("--rede-perda", type=float, default=None, help="Probabilidade de perda de cada pacote (0 a 1); padrão: config.yaml (rede_simulada)")
    p.add_argument(
        "--integral",
        action="store_true",
        help="Soma uma AÇÃO INTEGRAL à saída do PPO (corrige o erro de regime nos patamares). Só com --controlador ppo. "
             "Use com --suavizacao 1.",
    )
    p.add_argument("--integral-ki", type=float, default=0.003, help="Ganho da ação integral (padrão validado: 0,003)")
    p.add_argument("--integral-limite", type=float, default=0.35, help="Contribuição máxima da ação integral em u (padrão: 0,35)")
    p.add_argument(
        "--tolerancias",
        default="atuais",
        help="Janelas de tolerância dos patamares (desnaturação/anelamento/extensão, °C): um NOME definido no config.yaml "
             "(atuais = 1,3/1,5/1,5; nominais = 1,0/1,0/1,2; finais = 1,0/1,0/1,5), 'perfil' (as de pcr_profile) ou TRÊS NÚMEROS, "
             "por exemplo --tolerancias 1.0,1.0,2.0",
    )
    p.add_argument("--config", default=None, help="arquivo de configuração (padrão: ./config.yaml ou o da raiz do projeto); ver config.yaml")
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--rotulo", default=None, help="nome curto do ensaio (por exemplo C07-PPO24-1ac). Entra no nome da pasta e no meta.json, e o ensaio já fica registrado em logs/REGISTRO_ENSAIOS.csv ao COMEÇAR")
    p.add_argument("--kp", type=float, default=0.40)
    p.add_argument("--ki", type=float, default=0.004)
    p.add_argument("--kd", type=float, default=1.00)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pcr_control",
        description="Controle térmico de termociclador PCR (PID e PPO) com safety shield.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    p_sim = sub.add_parser("simular", help="Roda no gêmeo digital FOPDT (sem hardware)")
    _comuns(p_sim)
    p_sim.add_argument("--randomizar", action="store_true", help="Randomiza alpha/beta/T inicial por episódio")
    p_sim.add_argument(
        "--resolucao",
        type=float,
        default=0.0,
        help="Quantização do sensor simulado em °C (0 = ideal; 0.25 = DS18B20 a 10 bits, como na bancada)",
    )

    p_exe = sub.add_parser("executar", help="Roda na bancada real via serial (ESP32)")
    _comuns(p_exe)
    p_exe.add_argument("--porta", default=None, help="Ex.: COM3 ou /dev/ttyUSB0 (padrão: auto-detecção)")
    p_exe.add_argument("--baud", type=int, default=115200)
    p_exe.add_argument("--transporte", choices=["serial", "udp"], default="serial", help="serial = cabo USB (padrão); udp = Wi-Fi (exige --ip)")
    p_exe.add_argument("--ip", default=None, help="endereço IP do ESP32 (só com --transporte udp; o ESP32 mostra o IP na serial ao ligar)")
    p_exe.add_argument("--porta-udp", type=int, default=4242, help="porta UDP do ESP32 (padrão 4242)")
    p_exe.add_argument("--porta-local-udp", type=int, default=4243, help="porta UDP do PC que recebe a telemetria (padrão 4243)")
    p_exe.add_argument("--confirmo", action="store_true", help="Pula a confirmação interativa de segurança")

    p_car = sub.add_parser("caracterizar", help="Ensaio em malha aberta (comando fixo) para identificar a planta e o cooler")
    p_car.add_argument("--tag", required=True, help="Nome do ensaio (ex.: resf_passivo_cooler_off)")
    p_car.add_argument("--porta", default=None, help="Ex.: COM3 (padrão: auto-detecção)")
    p_car.add_argument("--baud", type=int, default=115200)
    p_car.add_argument("--transporte", choices=["serial", "udp"], default="serial", help="serial = cabo USB (padrão); udp = Wi-Fi (exige --ip)")
    p_car.add_argument("--ip", default=None, help="endereço IP do ESP32 (só com --transporte udp; o ESP32 mostra o IP na serial ao ligar)")
    p_car.add_argument("--porta-udp", type=int, default=4242, help="porta UDP do ESP32 (padrão 4242)")
    p_car.add_argument("--porta-local-udp", type=int, default=4243, help="porta UDP do PC que recebe a telemetria (padrão 4243)")
    p_car.add_argument("--u", type=float, default=0.0, help="Comando fixo da Peltier, de -1 a +1 (+ aquece)")
    p_car.add_argument("--ventoinha", choices=["auto", "0", "1"], default="auto",
                       help="Cooler superior: auto = regra do firmware (u < -0,3); 0 = forçar desligado; 1 = forçar ligado")
    p_car.add_argument("--duracao", type=float, default=600.0, help="Duração máxima do ensaio, em s (sem contar o pré-aquecimento)")
    p_car.add_argument("--preaquecer", type=float, default=None, help="Antes do ensaio, aquece (u = +1, cooler off) até esta temperatura")
    p_car.add_argument("--espera", type=float, default=0.0,
                       help="Depois do pré-aquecimento e antes do ensaio, mantém u = 0 e cooler superior desligado por este tempo (s), "
                            "para o sistema ficar parado antes do degrau (usado para medir atrasos)")
    p_car.add_argument("--parar-abaixo", type=float, default=None, help="Termina quando a temperatura chegar a este valor ou menos")
    p_car.add_argument("--parar-acima", type=float, default=None, help="Termina quando a temperatura chegar a este valor ou mais")
    p_car.add_argument("--temp-max", type=float, default=90.0, help="Teto de segurança (°C) com Peltier aquecendo")
    p_car.add_argument("--max-preaquecimento", type=float, default=1200.0, help="Tempo máximo do pré-aquecimento, em s")
    p_car.add_argument("--logs-dir", default="logs")
    p_car.add_argument("--confirmo", action="store_true", help="Pula a confirmação interativa de segurança")

    p_plot = sub.add_parser("plotar", help="Gera painel (temperatura x setpoint, erro e ações) a partir de um CSV")
    p_plot.add_argument("--csv", required=True)
    p_plot.add_argument("--saida", default=None, help="PNG de saída (padrão: painel.png ao lado do CSV)")
    p_plot.add_argument("--mostrar", action="store_true", help="Abre a janela do matplotlib")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    # Windows: um processo que controla os ensaios pode pedir a parada com CTRL_BREAK_EVENT; aqui ele vira KeyboardInterrupt, igual ao Ctrl+C,
    # e o 'finally' do ensaio desliga a Peltier e fecha o log com status 'interrompido'.
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    parser = construir_parser()
    args = parser.parse_args(argv)
    if getattr(args, "config", None):
        definir_config(args.config)

    if args.comando == "plotar":
        plotar(args.csv, args.saida, args.mostrar)
        return 0

    if args.comando == "caracterizar":
        print("=" * 64)
        print("ATENÇÃO: ensaio em malha aberta na bancada física (comando fixo, sem controle).")
        print(f"  - Peltier u = {args.u:+.2f}, cooler superior = {args.ventoinha}, teto de segurança {args.temp_max:.0f} °C")
        print("  - Você presente e com acesso à fonte para desligar")
        print("=" * 64)
        if not args.confirmo:
            resposta = input("Digite SIM para continuar: ").strip().upper()
            if resposta != "SIM":
                print("Abortado.")
                return 1
        return caracterizar(args)

    if args.ciclos < 1:
        parser.error("--ciclos deve ser >= 1")
    if args.controlador == "ppo" and not args.modelo:
        parser.error("--modelo é obrigatório com --controlador ppo")

    if args.comando == "executar":
        print("=" * 64)
        print("ATENÇÃO: execução na bancada física.")
        print("  - Peltier, dissipador e cooler inferior (12 V) montados e funcionando")
        print("  - Fusível térmico/termostato independente instalado")
        print("  - Você presente e com acesso à fonte para desligar")
        print("=" * 64)
        if not args.confirmo:
            resposta = input("Digite SIM para continuar: ").strip().upper()
            if resposta != "SIM":
                print("Abortado.")
                return 1
        return rodar(args, "executar")

    return rodar(args, "simular")


if __name__ == "__main__":
    raise SystemExit(main())