"""Backend UDP (Wi-Fi) para o ESP32 do termociclador.

É o MESMO backend do serial (mesmo protocolo de texto, mesma validação física das leituras, mesmo tratamento de falhas e de
`definir_ventoinha`); só muda o transporte:

    PC -> ESP32 : datagrama "u:<float>\\n" ou "u:<float>,f:<float>\\n"  (porta `porta_esp`, padrão 4242)
    ESP32 -> PC : datagramas "t:XX.XX\\n", "alarm:...", "err:..."        (para o IP/porta de quem mandou o ÚLTIMO comando)

Em Wi-Fi real, latência, jitter e perda de pacotes acontecem naturalmente. Uma leitura que não chega é tratada como as leituras
inválidas da serial: o `ValidadorLeitura` repete a última válida e conta a falha (aborta após `falhas_max` seguidas).
O PC precisa receber UDP na `porta_local` (libere o Python no firewall do Windows, rede privada).
"""
from __future__ import annotations

import socket
from collections import deque
from typing import Deque, Optional

from pcr_control.serial_backend import MAX_SALTO_PADRAO, SerialBackend


class UdpBackend(SerialBackend):
    """Planta real: ESP32 + DS18B20 + BTS7960 via UDP/Wi-Fi."""

    def __init__(self, ip: str, porta_esp: int = 4242, porta_local: int = 4243, periodo: float = 1.0,
                 timeout_leitura: float = 1.0, falhas_max: int = 10, max_salto: float = MAX_SALTO_PADRAO) -> None:
        super().__init__(porta=None, baud=0, periodo=periodo, timeout_leitura=timeout_leitura, tempo_boot=0.0,
                         falhas_max=falhas_max, max_salto=max_salto)
        self.ip = str(ip)
        self.porta_esp = int(porta_esp)
        self.porta_local = int(porta_local)
        self._sock: Optional[socket.socket] = None
        self._fila: Deque[bytes] = deque()
        self.pacotes_enviados = 0
        self.pacotes_recebidos = 0

    def conectar(self) -> None:
        if self._sock is not None:
            return
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", self.porta_local))
        s.settimeout(0.1)
        self._sock = s
        self.porta = f"udp://{self.ip}:{self.porta_esp}"

    def _enviar(self, texto: str) -> None:
        if self._sock is None:
            raise ConnectionError("Socket UDP fechado.")
        self._sock.sendto(texto.encode("ascii"), (self.ip, self.porta_esp))
        self.pacotes_enviados += 1

    def _limpar_entrada(self) -> None:
        """Descarta os datagramas que já chegaram (leituras antigas), sem esperar."""
        self._fila.clear()
        if self._sock is None:
            return
        self._sock.setblocking(False)
        try:
            while True:
                self._sock.recvfrom(512)
        except (BlockingIOError, OSError):
            pass
        finally:
            self._sock.settimeout(0.1)

    def _ler_linha(self) -> bytes:
        """Devolve UMA linha (um datagrama pode trazer várias). b'' se nada chegou em 0,1 s ou veio de outro endereço."""
        if self._fila:
            return self._fila.popleft()
        if self._sock is None:
            return b""
        try:
            dados, origem = self._sock.recvfrom(512)
        except (socket.timeout, BlockingIOError):
            return b""
        except OSError:
            return b""
        if origem[0] != self.ip:                 # ignora pacotes de outros equipamentos da rede
            return b""
        self.pacotes_recebidos += 1
        for linha in dados.split(b"\n"):
            if linha.strip():
                self._fila.append(linha)
        return self._fila.popleft() if self._fila else b""

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._estado_seguro()
                self._sock.close()
            except Exception:
                pass
            self._sock = None
