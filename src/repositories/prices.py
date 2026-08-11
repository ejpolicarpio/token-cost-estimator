from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Protocol

from src.models.pricing import ModelPrice, PriceSheet
from src.services.pricing import PriceNotYetEffective, UnknownModelPrice


class PriceRepository(Protocol):
    async def price_for(self, model: str, at: date) -> ModelPrice: ...


class InMemoryPriceRepository:
    """Prices held in memory, indexed by exact model id.

    Exact match, not prefix. Phase 1 resolves tokenizers by prefix because
    dated snapshots share a vocabulary -- but they do not share a price:
    gpt-4o is $2.50/1M and gpt-4o-2024-05-13 is $5.00/1M. A prefix fallback
    here would silently halve the bill for a snapshot we have not recorded.
    """

    def __init__(self, prices: Iterable[ModelPrice]) -> None:
        self._by_model: dict[str, list[ModelPrice]] = {}

        for price in prices:
            self._by_model.setdefault(price.model.lower(), []).append(price)

        # Newest first, so a lookup takes the first entry already in effect.
        for entries in self._by_model.values():
            entries.sort(key=lambda p: p.effective_from, reverse=True)

    @classmethod
    def from_directory(cls, path: Path) -> InMemoryPriceRepository:
        prices: list[ModelPrice] = []

        for file in sorted(Path(path).glob("*.json")):
            sheet = PriceSheet.model_validate_json(file.read_text())
            prices.extend(sheet.to_prices())

        return cls(prices)

    async def price_for(self, model: str, at: date) -> ModelPrice:
        entries = self._by_model.get(model.strip().lower())

        if not entries:
            raise UnknownModelPrice(model)

        for entry in entries:
            if entry.effective_from <= at:
                return entry

        raise PriceNotYetEffective(model, at, entries[-1].effective_from)

    def models(self) -> list[str]:
        return sorted(self._by_model)
