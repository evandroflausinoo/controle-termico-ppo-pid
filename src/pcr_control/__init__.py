"""pcr_control: controle térmico de termociclador PCR (ESP32 + PID / PPO).

Este módulo é a base do pacote e NÃO importa nenhum outro submódulo, o que
elimina dependências circulares. Os demais módulos usam `float_seguro` daqui.

Uso (a partir da raiz do projeto):
    PYTHONPATH=src python -m pcr_control.cli simular --controlador pid
"""

from __future__ import annotations

import math
from typing import Any

__version__ = "2.0.0"


def float_seguro(
    valor: Any,
    padrao: float = 0.0,
    minimo: float = -1.0e9,
    maximo: float = 1.0e9,
) -> float:
    """Converte qualquer valor em float finito. None/NaN/Inf/ilegível -> `padrao`."""
    try:
        if valor is None:
            return float(padrao)
        if hasattr(valor, "item") and getattr(valor, "size", 1) == 1:
            valor = valor.item()
        if isinstance(valor, (bytes, bytearray)):
            valor = valor.decode("ascii", errors="ignore")
        resultado = float(valor)
    except (TypeError, ValueError, OverflowError, AttributeError):
        return float(padrao)
    if math.isnan(resultado) or math.isinf(resultado):
        return float(padrao)
    return max(float(minimo), min(float(maximo), resultado))


__all__ = ["__version__", "float_seguro"]
