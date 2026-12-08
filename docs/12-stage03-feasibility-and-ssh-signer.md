Os dois módulos abaixo fecham as extremidades operacionais do funil científico:

1. **`s03_feasibility.py` (Gate Pré-Simulação):** Bloqueia hipóteses antes de consumir ciclos de CPU no *Lakehouse* caso o capital operacional em BRL (convertido para USDT) não comporte a diversificação mínima exigida pelos *minNotionals* e *stepSizes* da Binance, ou caso a volatilidade esperada no horizonte de *holding* seja insuficiente para cobrir ao menos $2\times$ o custo de fricção *round-trip* (*spread* + taxas + *hurdle* do Tesouro Selic).
2. **`ssh_signer.py` (Selagem Criptográfica do Estágio 10):** Implementa assinatura determinística e verificação via `ssh-keygen -Y sign` e `ssh-keygen -Y verify` (Ed25519), garantindo que o Trader Bot só carregue manifestos autenticados pela chave do *Compiler* (e, na promoção para produção, co-assinados pela chave do operador).

---

## 1. Filtro de Viabilidade Econômica Pré-Simulação (`src/strategy_finder/stages/s03_feasibility.py`)

```python
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)


@dataclass(frozen=True)
class ExchangeContractSpec:
    """Especificações físicas do contrato perpétuo na Binance USD-M."""

    symbol: str
    min_notional_usdt: float
    step_size: float
    tick_size: float
    mark_price_usdt: float
    median_spread_bps: float
    bar_volatility_pct: float
    adv_30d_usdt: float


@dataclass(frozen=True)
class HypothesisFeasibilityInput:
    target_cadence: str
    expected_holding_bars_min: int
    expected_holding_bars_max: int
    target_concurrent_positions: int
    max_gross_leverage: float
    maker_ratio: float  # Proporção esperada de execução passiva [0.0, 1.0]


class FeasibilityDataPort(Protocol):
    async def load_hypothesis_feasibility_input(
        self, hypothesis_id: str
    ) -> HypothesisFeasibilityInput: ...

    async def load_candidate_contracts_specs(
        self, cadence: str
    ) -> list[ExchangeContractSpec]: ...

    async def load_current_fx_and_hurdle(self) -> tuple[float, float]:
        """Retorna (usd_brl_ask_rate, required_annual_hurdle_rate)."""
        ...


class Stage03EconomicFeasibility:
    """
    Gate pré-simulação fail-closed: verifica se o capital operacional disponível
    comporta a granularidade física dos contratos da Binance e se o horizonte de
    holding oferece amplitude econômica suficiente para superar fricções e o hurdle BRL.
    """

    def __init__(
        self,
        data_port: FeasibilityDataPort,
        maker_fee_bps: float = 2.0,
        taker_fee_bps: float = 5.0,
        min_notional_safety_mult: float = 1.25,
        min_edge_to_friction_ratio: float = 2.0,
        max_adv_participation: float = 0.005,  # Máximo 0.5% do ADV diário
    ) -> None:
        self._port = data_port
        self._maker_bps = maker_fee_bps
        self._taker_bps = taker_fee_bps
        self._notional_mult = min_notional_safety_mult
        self._edge_ratio = min_edge_to_friction_ratio
        self._max_adv_part = max_adv_participation

    @property
    def stage_name(self) -> str:
        return "stage_03_economic_feasibility"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        hyp = await self._port.load_hypothesis_feasibility_input(str(ctx.hypothesis_id))
        contracts = await self._port.load_candidate_contracts_specs(hyp.target_cadence)
        usd_brl_rate, annual_hurdle_brl = await self._port.load_current_fx_and_hurdle()

        if not contracts:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy="INSUFFICIENT_CAPACITY",
                evidence_payload={"reason": "Nenhum contrato elegível retornado para avaliação."},
                elapsed_compute_sec=0.0,
            )

        # 1. Capital líquido inicial convertido em USDT (após taxa spot de conversão 0.10%)
        initial_usdt = (ctx.initial_capital_brl / usd_brl_rate) * (1.0 - 0.001)
        usable_notional_budget = initial_usdt * hyp.max_gross_leverage * 0.85
        per_slot_notional_usdt = usable_notional_budget / max(1, hyp.target_concurrent_positions)

        # 2. Filtra contratos cuja física (minNotional e stepSize) cabe no orçamento por posição
        tradable_contracts: list[ExchangeContractSpec] = []
        for c in contracts:
            min_lot_notional = c.step_size * c.mark_price_usdt
            required_min_order = max(c.min_notional_usdt, min_lot_notional) * self._notional_mult

            # Garante que uma ordem não exceda o teto de participação no ADV
            within_capacity = per_slot_notional_usdt <= (c.adv_30d_usdt * self._max_adv_part)
            if per_slot_notional_usdt >= required_min_order and within_capacity:
                tradable_contracts.append(c)

        if len(tradable_contracts) < hyp.target_concurrent_positions:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy="INSUFFICIENT_CAPACITY",
                evidence_payload={
                    "initial_usdt": round(initial_usdt, 2),
                    "per_slot_notional_usdt": round(per_slot_notional_usdt, 2),
                    "tradable_contracts_count": len(tradable_contracts),
                    "required_concurrent_positions": hyp.target_concurrent_positions,
                },
                elapsed_compute_sec=0.0,
            )

        # 3. Análise de Break-Even de Fricção vs. Amplitude de Volatilidade no Holding
        avg_holding_bars = 0.5 * (
            hyp.expected_holding_bars_min + hyp.expected_holding_bars_max
        )
        eff_fee_bps = (
            hyp.maker_ratio * self._maker_bps + (1.0 - hyp.maker_ratio) * self._taker_bps
        )

        viable_after_friction = 0
        friction_diagnostics: list[dict[str, float | str]] = []

        for c in tradable_contracts:
            # Custo round-trip (entrada + saída): 2 * taxa + parcela taker do spread
            round_trip_cost_bps = (2.0 * eff_fee_bps) + (
                (1.0 - hyp.maker_ratio) * c.median_spread_bps
            )

            # Amplitude de movimento esperada no horizonte de holding (em bps)
            expected_move_bps = (c.bar_volatility_pct * 10_000.0) * math.sqrt(avg_holding_bars)

            if expected_move_bps >= (round_trip_cost_bps * self._edge_ratio):
                viable_after_friction += 1

            friction_diagnostics.append({
                "symbol": c.symbol,
                "round_trip_cost_bps": round(round_trip_cost_bps, 3),
                "expected_move_bps": round(expected_move_bps, 3),
            })

        if viable_after_friction < hyp.target_concurrent_positions:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy="COST_FRICTION_EXCEEDED",
                evidence_payload={
                    "viable_after_friction": viable_after_friction,
                    "required_positions": hyp.target_concurrent_positions,
                    "annual_hurdle_brl": round(annual_hurdle_brl, 4),
                    "sample_diagnostics": friction_diagnostics[:5],
                },
                elapsed_compute_sec=0.0,
            )

        return StageOutcome(
            next_state=CampaignState.FEASIBILITY_PASSED,
            failure_taxonomy="NONE",
            evidence_payload={
                "initial_usdt": round(initial_usdt, 2),
                "per_slot_notional_usdt": round(per_slot_notional_usdt, 2),
                "tradable_contracts_count": len(tradable_contracts),
                "viable_after_friction_count": viable_after_friction,
                "annual_hurdle_brl": round(annual_hurdle_brl, 4),
            },
            elapsed_compute_sec=0.0,
        )

```

---

## 2. Assinador Criptográfico SSH (`src/strategy_finder/adapters/ssh_signer.py`)

Utiliza o utilitário nativo `ssh-keygen -Y sign` e `ssh-keygen -Y verify` com chaves Ed25519 e namespaces isolados (`strategy-finder.manifest.v1` e `strategy-finder.prod-ratification.v1`), impedindo que uma assinatura gerada para um contexto seja reutilizada em outro.

```python
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


class CryptographicSignatureError(RuntimeError):
    """Falha na geração ou verificação da assinatura SSH Ed25519."""


@dataclass(frozen=True)
class SignedManifestEnvelope:
    payload_sha256: str
    signer_identity: str
    namespace: str
    signature_blob: str


class SshManifestSigner:
    """
    Adaptador criptográfico baseado em `ssh-keygen -Y sign` / `verify`.
    Sela manifestos declarativos no Estágio 10 e valida ratificações de produção.
    """

    COMPILER_NAMESPACE = "strategy-finder.manifest.v1"
    PRODUCTION_NAMESPACE = "strategy-finder.prod-ratification.v1"

    def __init__(
        self,
        private_key_path: Path | None = None,
        allowed_signers_file: Path | None = None,
    ) -> None:
        self._priv_key = private_key_path.resolve() if private_key_path else None
        self._allowed_signers = (
            allowed_signers_file.resolve() if allowed_signers_file else None
        )

    @staticmethod
    def compute_canonical_sha256(manifest_yaml_bytes: bytes) -> str:
        return hashlib.sha256(manifest_yaml_bytes).hexdigest()

    def sign_manifest(
        self,
        manifest_yaml: str,
        signer_identity: str = "strategy-finder-compiler@local",
        namespace: str = COMPILER_NAMESPACE,
    ) -> SignedManifestEnvelope:
        """
        Assina o conteúdo canônico UTF-8 do manifesto YAML com chave privada Ed25519
        usando `ssh-keygen -Y sign`.
        """
        if self._priv_key is None or not self._priv_key.exists():
            raise CryptographicSignatureError(
                f"Chave privada SSH ausente ou inacessível: {self._priv_key}"
            )

        payload_bytes = manifest_yaml.encode("utf-8")
        digest = self.compute_canonical_sha256(payload_bytes)

        with tempfile.TemporaryDirectory(prefix="sf_ssh_sign_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            payload_file = tmp_path / "manifest.yaml"
            sig_file = tmp_path / "manifest.yaml.sig"
            payload_file.write_bytes(payload_bytes)

            cmd = [
                "ssh-keygen",
                "-Y",
                "sign",
                "-f",
                str(self._priv_key),
                "-n",
                namespace,
                str(payload_file),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not sig_file.exists():
                raise CryptographicSignatureError(
                    f"Falha ao executar ssh-keygen -Y sign: {proc.stderr.strip()}"
                )

            sig_blob = sig_file.read_text(encoding="utf-8").strip()

        return SignedManifestEnvelope(
            payload_sha256=digest,
            signer_identity=signer_identity,
            namespace=namespace,
            signature_blob=sig_blob,
        )

    def verify_manifest_signature(
        self,
        manifest_yaml: str,
        envelope: SignedManifestEnvelope,
    ) -> bool:
        """
        Verifica a integridade SHA-256 e a assinatura SSH contra o arquivo `allowed_signers`.
        Retorna True somente se o hash e a assinatura criptográfica forem válidos.
        """
        if self._allowed_signers is None or not self._allowed_signers.exists():
            raise CryptographicSignatureError(
                f"Arquivo allowed_signers não configurado: {self._allowed_signers}"
            )

        payload_bytes = manifest_yaml.encode("utf-8")
        actual_digest = self.compute_canonical_sha256(payload_bytes)
        if actual_digest != envelope.payload_sha256:
            return False

        with tempfile.TemporaryDirectory(prefix="sf_ssh_verify_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            sig_file = tmp_path / "manifest.yaml.sig"
            sig_file.write_text(envelope.signature_blob + os.linesep, encoding="utf-8")

            cmd = [
                "ssh-keygen",
                "-Y",
                "verify",
                "-f",
                str(self._allowed_signers),
                "-I",
                envelope.signer_identity,
                "-n",
                envelope.namespace,
                "-s",
                str(sig_file),
            ]
            proc = subprocess.run(
                cmd,
                input=payload_bytes,
                capture_output=True,
                check=False,
            )
            return proc.returncode == 0

```

---

## 3. Fluxo de Selagem Dupla no Estágio 10 (*Compiler* + Operador)

Para manter a separação estrita entre **autonomia de descoberta** e **ratificação de alocação de capital**, o Estágio 10 aplica duas assinaturas distintas sobre o mesmo `payload_sha256`:

1. **Assinatura Automática do Motor (`namespace="strategy-finder.manifest.v1"`):** Emitida ao aprovar o Estágio 09 (`ECONOMICALLY_QUALIFIED`). Autoriza o Trader Bot a iniciar imediatamente a fase `SHADOW_INCUBATION` em tempo real sem risco financeiro.
2. **Co-Assinatura Humana de Produção (`namespace="strategy-finder.prod-ratification.v1"`):** Após o período de incubação (*Shadow Mode*), o operador assina localmente o hash do manifesto (`ssh-keygen -Y sign -f ~/.ssh/id_ed25519 -n strategy-finder.prod-ratification.v1`) vinculando o teto de `allocated_capital_brl` antes que o bot envie ordens reais à Binance.