"""Online scoring of one transaction with a model from the registry.

All feature logic comes from ``riskplat.features.compute_features`` (online mode, history passed
in). Nothing is re-implemented here, so the features equal the batch features for the same
events.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from riskplat.config import Config
from riskplat.features import compute_features
from riskplat.features.build import History, card_uid_of
from riskplat.models.registry import ModelBundle, RegistryError, get_current, load_model
from riskplat.serving.schemas import ScoreRequest

logger = logging.getLogger(__name__)

DECISION_BLOCK = "block"
DECISION_ALLOW = "allow"


class ModelUnavailableError(Exception):
    """Raised when no model could be loaded."""


@dataclass(frozen=True)
class ScoreResult:
    transaction_id: int
    score: float
    decision: str
    model_version: str


class Scorer:
    """A loaded model that scores requests. Safe to call from several threads."""

    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle
        self.threshold = float(bundle.metadata["threshold"])

    @classmethod
    def load(cls, cfg: Config, version: str | None = None) -> Scorer:
        """Load ``version``, or the version named in ``models/CURRENT``.

        Raises ``ModelUnavailableError`` (with the registry's explanation) if it cannot be loaded.
        """
        try:
            name = version if version is not None else get_current(cfg.models_dir)
            bundle = load_model(name, cfg.models_dir)
        except RegistryError as exc:
            raise ModelUnavailableError(str(exc)) from exc
        logger.info(
            "scorer_loaded version=%s data_source=%s threshold=%.4f",
            bundle.version,
            bundle.metadata.get("data_source"),
            float(bundle.metadata["threshold"]),
        )
        return cls(bundle)

    @property
    def version(self) -> str:
        return self.bundle.version

    @property
    def data_source(self) -> str | None:
        return self.bundle.metadata.get("data_source")

    @staticmethod
    def card_uid(request: ScoreRequest) -> str:
        """Key of the card in the history store (same definition as the batch path)."""
        return card_uid_of(request.card1, request.card2, request.card4, request.addr1)

    def warm_up(self) -> None:
        """Score one made-up transaction so the first real request does not pay for lazy
        initialisation (measured: the first request took about 150 ms, later ones about 10 ms)."""
        counts = dict.fromkeys(("c1", "c2", "c4", "c5", "c6", "c7", "c8", "c9", "c10"), 0.0)
        counts.update(dict.fromkeys(("c11", "c12", "c13", "c14"), 0.0))
        request = ScoreRequest(
            transaction_id=0,
            transaction_dt=0,
            transaction_amt=1.0,
            product_cd="W",
            card1=0,
            **counts,
        )
        Scorer.score(self, request, {})  # the class method, not an instance override

    def score(self, request: ScoreRequest, history: History) -> ScoreResult:
        """Score one transaction. ``history`` maps ``card_uid`` to earlier ``(ts, amount)``."""
        features = compute_features(request.to_frame(), history)
        score = float(self.bundle.score(features)[0])
        return ScoreResult(
            transaction_id=request.transaction_id,
            score=score,
            decision=DECISION_BLOCK if score >= self.threshold else DECISION_ALLOW,
            model_version=self.version,
        )
