"""Executa a política PPO treinada no Stable-Baselines3 (MlpPolicy 64x64, tanh) só com NumPy, sem PyTorch.

Lê os pesos do `policy.pth` dentro do .zip. O carregador recusa qualquer classe fora de uma lista curta: nada do arquivo é executado.
"""
from __future__ import annotations

import io
import json
import base64
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np


class _Desserializador(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, *a: ("tensor", storage, offset, tuple(size), tuple(stride))
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if name.endswith("Storage"):
            return name
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> Any:
        return ("storage", pid[1], pid[2], pid[4])


_TANH = type("Tanh", (), {})        # marcador: só a ativação Tanh do torch é aceita ao ler os argumentos da rede


class _LeitorKwargs(pickle.Unpickler):
    """Lê o pickle dos policy_kwargs recusando QUALQUER classe que não seja a Tanh do torch (nada é executado)."""
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("torch.nn.modules.activation", "Tanh"):
            return _TANH
        raise pickle.UnpicklingError(f"classe não permitida em policy_kwargs: {module}.{name}")


def _kwargs_equivalentes_ao_padrao(pk: Dict[str, Any]) -> bool:
    """True se os policy_kwargs descrevem a rede PADRÃO do SB3 para o PPO: política e valor com 2 camadas de 64 e ativação Tanh.
    `log_std_init` é aceito porque só define o valor INICIAL do ruído; o valor treinado está nos pesos (log_std)."""
    try:
        d = _LeitorKwargs(io.BytesIO(base64.b64decode(pk[":serialized:"]))).load()
    except Exception:                                   # noqa: BLE001
        return False
    if not isinstance(d, dict) or set(d) - {"log_std_init", "net_arch", "activation_fn"}:
        return False
    na = d.get("net_arch", {"pi": [64, 64], "vf": [64, 64]})
    return (isinstance(na, dict) and na.get("pi") == [64, 64] and na.get("vf") == [64, 64] and set(na) == {"pi", "vf"}
            and d.get("activation_fn", _TANH) is _TANH)


def carregar_pesos(caminho: Union[str, Path]) -> Dict[str, np.ndarray]:
    z = zipfile.ZipFile(caminho)
    meta = json.loads(z.read("data").decode("utf-8"))
    if meta.get("policy_kwargs") and not _kwargs_equivalentes_ao_padrao(meta["policy_kwargs"]):
        raise ValueError(f"policy_kwargs não padrão ({meta['policy_kwargs']}): rede fora do formato suportado")
    interno = zipfile.ZipFile(io.BytesIO(z.read("policy.pth")))
    pkl = [n for n in interno.namelist() if n.endswith("data.pkl")][0]
    raiz = pkl[: -len("data.pkl")]
    objeto = _Desserializador(io.BytesIO(interno.read(pkl))).load()
    pesos: Dict[str, np.ndarray] = {}
    for nome, t in objeto.items():
        _, storage, offset, size, stride = t
        dados = np.frombuffer(interno.read(f"{raiz}data/{storage[2]}"), dtype="<f4")
        if size:
            arr = np.lib.stride_tricks.as_strided(dados[offset:], shape=size, strides=[s * 4 for s in stride]).copy()
        else:
            arr = dados[offset: offset + 1].copy()
        pesos[nome] = arr.astype(np.float64)
    return pesos


CHAVES_ATOR = (
    "mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.0.bias",
    "mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias",
    "action_net.weight", "action_net.bias",
)


class PoliticaNumpy:
    """Política determinística: tanh(W1 x) -> tanh(W2 h) -> action_net, recortada nos limites da ação."""

    def __init__(self, origem: Union[str, Path, Dict[str, np.ndarray]]) -> None:
        self.w: Dict[str, np.ndarray] = origem if isinstance(origem, dict) else carregar_pesos(origem)
        for chave in CHAVES_ATOR:
            if chave not in self.w:
                raise ValueError(f"peso ausente: {chave}")
        self.n_entradas = int(self.w["mlp_extractor.policy_net.0.weight"].shape[1])
        self.n_acoes = int(self.w["action_net.weight"].shape[0])
        if self.w["mlp_extractor.policy_net.0.weight"].shape[0] != 64 or self.w["mlp_extractor.policy_net.2.weight"].shape != (64, 64):
            raise ValueError("a rede não é a MlpPolicy padrão 64x64")
        if self.n_acoes not in (1, 2):
            raise ValueError(f"número de ações não suportado: {self.n_acoes}")

    @classmethod
    def de_pesos(cls, pesos: Dict[str, np.ndarray]) -> "PoliticaNumpy":
        return cls(pesos)

    @property
    def desvio(self) -> np.ndarray:
        return np.exp(self.w["log_std"]) if "log_std" in self.w else np.array([])

    def prever(self, obs: Any) -> Union[float, np.ndarray]:
        """1 ação: float em [-1, 1]. 2 ações: array [potência em [-1, 1], cooler em [0, 1]]."""
        w = self.w
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        if x.size != self.n_entradas:
            raise ValueError(f"observação com {x.size} números; o modelo espera {self.n_entradas}")
        h = np.tanh(w["mlp_extractor.policy_net.0.weight"] @ x + w["mlp_extractor.policy_net.0.bias"])
        h = np.tanh(w["mlp_extractor.policy_net.2.weight"] @ h + w["mlp_extractor.policy_net.2.bias"])
        a = w["action_net.weight"] @ h + w["action_net.bias"]
        if self.n_acoes == 1:
            return float(np.clip(a[0], -1.0, 1.0))
        return np.array([np.clip(a[0], -1.0, 1.0), np.clip(a[1], 0.0, 1.0)], dtype=np.float64)

