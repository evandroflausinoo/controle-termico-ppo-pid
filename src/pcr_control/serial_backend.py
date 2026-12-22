"""Backend serial (UART) para o ESP32 do termociclador.

- 115200 baud, cadência cravada de 1 comando por segundo (dt = 1,0 s).
- Comando estrito: "u:{u:.3f}\\n" (o firmware aciona o cooler superior por u).
- Telemetria esperada: "t:XX.XX\\n" (também aceita "temp:XX.XX").
- Validação física das leituras: rejeita None, NaN/Inf, valores fora de
  [15,0 ; 105,0] °C, os códigos de falha do DS18B20 (-127,0 ; 85,0 ; 0,0) e saltos
  maiores que `max_salto` entre leituras consecutivas.

A interface é compatível com a da planta simulada do ambiente:
    reset() -> float           step(u, dt=None) -> (temperatura, glitch_descartado)
    tempo, emergencia          semear(semente), close()
Este módulo só depende de `float_seguro` (sem import circular).
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Optional, Tuple

from pcr_control import float_seguro

TEMP_MIN_VALIDA = 15.0
TEMP_MAX_VALIDA = 105.0
CODIGOS_FALHA_DS18B20 = (-127.0, 85.0, 0.0)
MAX_SALTO_PADRAO = 8.0

_REGEX_TEMP = re.compile(r"^(?:t|temp)\s*:\s*([-+]?\d+(?:\.\d+)?)\s*$", re.IGNORECASE)
# Telemetria com ECO do firmware: "t:25.00,u:0.580,f:1" (temperatura, potência que o ESP32 REALMENTE aplicou na ponte H e estado do pino do cooler).
# O formato antigo "t:25.00" continua aceito.
_REGEX_ECO = re.compile(
    r"^(?:t|temp)\s*:\s*([-+]?\d+(?:\.\d+)?)\s*,\s*u\s*:\s*([-+]?\d+(?:\.\d+)?)\s*,\s*f\s*:\s*([01])\s*$", re.IGNORECASE
)


def leitura_fisicamente_valida(bruto: Optional[float]) -> bool:
    """True se a leitura passa em todos os testes físicos estáticos."""
    if bruto is None:
        return False
    try:
        valor = float(bruto)
    except (TypeError, ValueError):
        return False
    if math.isnan(valor) or math.isinf(valor):
        return False
    if valor < TEMP_MIN_VALIDA or valor > TEMP_MAX_VALIDA:
        return False
    return not any(abs(valor - codigo) < 1.0e-9 for codigo in CODIGOS_FALHA_DS18B20)


class ValidadorLeitura:
    """Mantém a última leitura válida e substitui as rejeitadas por ela."""

    def __init__(self, max_salto: float = MAX_SALTO_PADRAO, max_rejeicoes: int = 5) -> None:
        self.max_salto = float(max_salto)
        self.max_rejeicoes = int(max_rejeicoes)
        self.reset()

    def reset(self) -> None:
        self.ultimo: Optional[float] = None
        self.rejeicoes_seguidas = 0

    def aplicar(self, bruto: Optional[float]) -> Tuple[float, bool]:
        """Devolve (temperatura_valida, descartado)."""
        plausivel = leitura_fisicamente_valida(bruto)
        aceita = plausivel
        if plausivel and self.ultimo is not None and abs(float(bruto) - self.ultimo) > self.max_salto:
            aceita = False

        if aceita:
            self.ultimo = float(bruto)
            self.rejeicoes_seguidas = 0
            return self.ultimo, False

        if self.ultimo is None:
            raise RuntimeError("Nenhuma leitura válida disponível para substituir a rejeitada.")

        self.rejeicoes_seguidas += 1
        # Salto plausível e persistente: passa a ser a nova realidade (nunca códigos de falha).
        if plausivel and self.rejeicoes_seguidas >= self.max_rejeicoes:
            self.ultimo = float(bruto)
            self.rejeicoes_seguidas = 0
            return self.ultimo, True
        return float(self.ultimo), True


class SerialBackend:
    """Planta real: ESP32 + DS18B20 + BTS7960 via UART."""

    VIDS_CONHECIDOS = {0x10C4, 0x1A86, 0x0403, 0x303A}   # CP210x, CH340, FTDI, Espressif

    def __init__(
        self,
        porta: Optional[str] = None,
        baud: int = 115200,
        periodo: float = 1.0,
        timeout_leitura: float = 1.0,
        tempo_boot: float = 2.5,
        falhas_max: int = 10,
        max_salto: float = MAX_SALTO_PADRAO,
    ) -> None:
        self.porta = porta
        self.baud = int(baud)
        self.periodo = float(periodo)
        self.timeout_leitura = float(timeout_leitura)
        self.tempo_boot = float(tempo_boot)
        self.falhas_max = int(falhas_max)
        self.validador = ValidadorLeitura(max_salto=max_salto)

        self._ser: Any = None
        self._t0 = time.monotonic()
        self._proximo_ciclo: Optional[float] = None
        self._falhas_consecutivas = 0
        self._ventoinha_pendente: Optional[float] = None     # None = regra do firmware (u < -0.3); 1.0/0.0 = cooler FORÇADO
        self.u_hw: Optional[float] = None                    # eco do firmware: potência realmente aplicada na ponte H (None = firmware sem eco)
        self.fan_hw: Optional[float] = None                  # eco do firmware: estado do pino do cooler (0/1)
        self.emergencia = False
        self.motivo_emergencia = ""

    # ------------------------------------------------------------------
    @property
    def tempo(self) -> float:
        return time.monotonic() - self._t0

    def semear(self, semente: Optional[int]) -> None:
        return None

    def _detectar_porta(self) -> str:
        from serial.tools import list_ports

        portas = list(list_ports.comports())
        if not portas:
            raise ConnectionError("Nenhuma porta serial encontrada. Informe --porta.")
        for p in portas:
            if p.vid in self.VIDS_CONHECIDOS:
                return p.device
        return portas[0].device

    def conectar(self) -> None:
        if self._ser is not None and self._ser.is_open:
            return
        import serial

        porta = self.porta or self._detectar_porta()
        self._ser = serial.Serial(porta, self.baud, timeout=0.1, write_timeout=1.0)
        self.porta = porta
        time.sleep(self.tempo_boot)          # boot do ESP32 após reset por DTR
        self._ser.reset_input_buffer()

    def _enviar(self, texto: str) -> None:
        if self._ser is None or not self._ser.is_open:
            raise ConnectionError("Porta serial fechada.")
        self._ser.write(texto.encode("ascii"))
        self._ser.flush()

    # --- escala de potência ---
    # Escalas (0 a 1) aplicadas ao comando ENVIADO ao ESP32: uma para u > 0 (aquecimento) e outra para u < 0 (resfriamento). Servem para fazer uma Peltier
    # mais forte se comportar como a antiga. A observação da rede NÃO muda (ela segue "vendo" a potência que pediu). Padrão: 1,0 e 1,0 (sem efeito).
    escala_aquecimento: float = 1.0
    escala_resfriamento: float = 1.0

    def _u_fisico(self, u: float) -> float:
        esc = self.escala_aquecimento if u > 0 else self.escala_resfriamento
        return float(u) * max(0.0, min(1.0, float(esc)))

    # --- pontos onde o transporte (serial ou UDP) é trocado ---
    def _limpar_entrada(self) -> None:
        self._ser.reset_input_buffer()

    def _ler_linha(self) -> bytes:
        return self._ser.readline()

    def _interpretar_linha(self, bruto: bytes) -> Optional[float]:
        linha = bruto.decode("ascii", errors="ignore").strip()
        if not linha:
            return None
        if linha.lower().startswith("alarm"):
            if "overtemp" in linha.lower():
                self.emergencia = True
                self.motivo_emergencia = linha
            return None
        eco = _REGEX_ECO.match(linha)
        if eco:                                          # guarda o que o ESP32 diz ter APLICADO (None enquanto o firmware for o antigo)
            u_hw = float_seguro(eco.group(2), float("nan"))
            if math.isfinite(u_hw):
                self.u_hw = max(-1.0, min(1.0, u_hw))
                self.fan_hw = float(eco.group(3))
            linha = f"t:{eco.group(1)}"
        correspondencia = _REGEX_TEMP.match(linha)
        if correspondencia:
            valor = float_seguro(correspondencia.group(1), float("nan"))
            if math.isfinite(valor):
                return valor
        return None

    def _ler_ultima(self, limite: float, extra: float) -> Optional[float]:
        """Lê até `limite` (monotonic) e devolve a última leitura recebida.

        A leitura é devolvida mesmo que inválida (a validação é do `ValidadorLeitura`).
        Se nada chegou até `limite`, espera até `extra` s adicionais.
        """
        ultima: Optional[float] = None
        fim_extra = limite + extra
        while True:
            agora = time.monotonic()
            if agora >= limite and (ultima is not None or agora >= fim_extra):
                break
            try:
                bruto = self._ler_linha()
            except Exception:
                return ultima
            if not bruto:
                continue
            valor = self._interpretar_linha(bruto)
            if valor is not None:
                ultima = valor
        return ultima

    # ------------------------------------------------------------------
    def reset(self) -> float:
        self.conectar()
        self.emergencia = False
        self.motivo_emergencia = ""
        self.validador.reset()
        self._falhas_consecutivas = 0
        self._ventoinha_pendente = None

        self._enviar("u:0.000\n")
        primeira: Optional[float] = None
        for _ in range(10):
            bruto = self._ler_ultima(time.monotonic() + 1.0, self.timeout_leitura)
            if leitura_fisicamente_valida(bruto):
                primeira = float(bruto)
                break
            self._enviar("u:0.000\n")        # mantém o watchdog do firmware alimentado
        if primeira is None:
            raise ConnectionError(
                "ESP32 não enviou nenhuma leitura válida em [15, 105] °C (sensor, cabo ou baud?)."
            )
        temp, _ = self.validador.aplicar(primeira)
        self._t0 = time.monotonic()
        self._proximo_ciclo = self._t0
        return float(temp)

    def step(
        self, u: float, dt: Optional[float] = None, ventoinha: Optional[float] = None
    ) -> Tuple[float, bool]:
        """Envia o comando e devolve a temperatura do fim do período.

        `ventoinha` (opcional) FORÇA o cooler superior: >= 0.5 liga, < 0.5 desliga. Sem ele
        (padrão) o firmware decide sozinho pela regra u < -0.3. Usado nos ensaios de
        caracterização; o laço de controle normal nunca o utiliza.
        """
        periodo = float(dt) if dt else self.periodo
        u = float_seguro(u, 0.0, -1.0, 1.0)
        u_env = self._u_fisico(u)                    # MODO DE COMPATIBILIDADE: escala o comando ENVIADO (1,0 = sem escala)

        self._limpar_entrada()                       # descarta leituras antigas
        if ventoinha is None:
            ventoinha = self._ventoinha_pendente          # pedido do ambiente (modelos de 2 ações); None = regra do firmware
            if ventoinha is None and self.escala_resfriamento != 1.0:
                # Compatibilidade: o firmware aplicaria a regra u < -0,3 ao u JÁ ESCALADO. Para manter a regra que o modelo conhece (sobre o u da rede),
                # o PC decide o cooler pelo u sem escala e o FORÇA (f:).
                ventoinha = 1.0 if u < -0.3 else 0.0
        if ventoinha is None:
            self._enviar(f"u:{u_env:.3f}\n")
        else:
            self._enviar(f"u:{u_env:.3f},f:{1.0 if float(ventoinha) >= 0.5 else 0.0:.3f}\n")

        agora = time.monotonic()
        if self._proximo_ciclo is None or agora - self._proximo_ciclo > periodo:
            self._proximo_ciclo = agora              # laço atrasado: reancora
        self._proximo_ciclo += periodo
        bruto = self._ler_ultima(self._proximo_ciclo, self.timeout_leitura)

        temp, descartado = self.validador.aplicar(bruto)
        if descartado:
            self._falhas_consecutivas += 1
        else:
            self._falhas_consecutivas = 0

        if self._falhas_consecutivas > self.falhas_max:
            self._estado_seguro()
            raise ConnectionError(
                f"{self._falhas_consecutivas} leituras inválidas consecutivas; Peltier desligada."
            )
        return float(temp), bool(descartado)

    def definir_ventoinha(self, valor: Optional[float]) -> None:
        """Cooler superior para o PRÓXIMO step(): 1.0 liga, 0.0 desliga (forçado); None = só a regra do firmware (u < -0.3).
        Sem este método, o emulador de rede (PlantaComRede) descartaria em silêncio o pedido de cooler de um modelo de 2 ações."""
        self._ventoinha_pendente = None if valor is None else float(valor)

    def _estado_seguro(self) -> None:
        try:
            self._enviar("u:0.000\n")
        except Exception:
            pass

    def close(self) -> None:
        if self._ser is not None:
            try:
                if self._ser.is_open:
                    self._estado_seguro()
                    self._ser.close()
            except Exception:
                pass
            self._ser = None
