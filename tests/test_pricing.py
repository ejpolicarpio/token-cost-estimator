from datetime import date
from decimal import Decimal

import pytest

from src.models.pricing import Cost, ModelPrice, PriceSheet, TokenUsage
from src.repositories.prices import InMemoryPriceRepository
from src.services.pricing import (
    CENTS,
    MICROS,
    CachedRateUnavailable,
    PriceNotYetEffective,
    UnknownModelPrice,
    cost_of,
    to_display,
)

TODAY = date(2026, 8, 11)


def price(
    model: str = "test-model",
    input: str = "2.50",
    output: str = "10.00",
    cached_input: str | None = "1.25",
    effective_from: date = date(2026, 1, 1),
) -> ModelPrice:
    return ModelPrice(
        model=model,
        provider="test",
        currency="USD",
        effective_from=effective_from,
        input=Decimal(input),
        output=Decimal(output),
        cached_input=Decimal(cached_input) if cached_input is not None else None,
    )


class TestCosting:
    def test_input_and_output_are_priced_separately(self):
        cost = cost_of(
            TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000),
            price(),
        )

        assert cost.input_cost == Decimal("2.50")
        assert cost.output_cost == Decimal("10.00")
        assert cost.total == Decimal("12.50")

    def test_arithmetic_is_exact_not_floating_point(self):
        # 0.1 + 0.2 != 0.3 in binary floating point. It must here.
        cost = cost_of(
            TokenUsage(prompt_tokens=100_000, completion_tokens=20_000),
            price(input="1.00", output="1.00", cached_input=None),
        )

        assert cost.total == Decimal("0.12")
        assert str(cost.total) == "0.12"

    def test_a_realistic_small_request_is_not_rounded_to_zero(self):
        """26 tokens of gpt-4o costs a small fraction of a cent. Rounding per
        request would report it, and every request like it, as free."""
        cost = cost_of(TokenUsage(prompt_tokens=26, completion_tokens=0), price())

        assert cost.total == Decimal("0.000065")
        assert cost.total > 0
        # Only at display does it become zero, which is why display is the
        # last step and never feeds back into arithmetic.
        assert to_display(cost.total, CENTS) == Decimal("0.00")

    def test_a_million_such_requests_still_add_up(self):
        one = cost_of(TokenUsage(prompt_tokens=26, completion_tokens=0), price()).total

        assert one * 1_000_000 == Decimal("65.000000")
        assert to_display(one * 1_000_000) == Decimal("65.00")

    def test_cached_tokens_are_charged_at_the_cached_rate(self):
        cost = cost_of(
            TokenUsage(
                prompt_tokens=1_000_000,
                cached_prompt_tokens=400_000,
                completion_tokens=0,
            ),
            price(),
        )

        # 600k at $2.50/1M + 400k at $1.25/1M
        assert cost.input_cost == Decimal("1.50")
        assert cost.cached_input_cost == Decimal("0.50")
        assert cost.total == Decimal("2.00")

    def test_cached_tokens_are_a_subset_not_an_addition(self):
        """Cached prompt tokens are prompt tokens that hit the cache, so they
        must never be billed twice."""
        full = cost_of(
            TokenUsage(prompt_tokens=1_000_000, completion_tokens=0), price()
        )
        half_cached = cost_of(
            TokenUsage(
                prompt_tokens=1_000_000,
                cached_prompt_tokens=1_000_000,
                completion_tokens=0,
            ),
            price(),
        )

        assert full.total == Decimal("2.50")
        assert half_cached.total == Decimal("1.25")

    def test_cached_exceeding_prompt_is_rejected(self):
        with pytest.raises(ValueError, match="exceeds"):
            TokenUsage(prompt_tokens=10, cached_prompt_tokens=11, completion_tokens=0)

    def test_cached_tokens_on_a_model_without_a_cached_rate_raise(self):
        with pytest.raises(CachedRateUnavailable):
            cost_of(
                TokenUsage(
                    prompt_tokens=100, cached_prompt_tokens=10, completion_tokens=0
                ),
                price(cached_input=None),
            )

    def test_no_cached_rate_is_fine_when_nothing_was_cached(self):
        cost = cost_of(
            TokenUsage(prompt_tokens=1_000_000, completion_tokens=0),
            price(cached_input=None),
        )

        assert cost.total == Decimal("2.50")

    def test_free_is_a_real_price(self):
        cost = cost_of(
            TokenUsage(prompt_tokens=999_999, completion_tokens=999_999),
            price(input="0", output="0", cached_input="0"),
        )

        assert cost.total == Decimal("0")

    def test_zero_usage_costs_nothing(self):
        cost = cost_of(TokenUsage(prompt_tokens=0, completion_tokens=0), price())

        assert cost.total == Decimal("0")


class TestRounding:
    @pytest.mark.parametrize(
        ("amount", "expected"),
        [
            ("0.005", "0.01"),  # half rounds up, not to even
            ("0.015", "0.02"),
            ("0.014", "0.01"),
            ("1.005", "1.01"),
        ],
    )
    def test_half_up_not_bankers(self, amount, expected):
        assert to_display(Decimal(amount)) == Decimal(expected)

    def test_micros_precision_keeps_small_costs_visible(self):
        assert to_display(Decimal("0.000065"), MICROS) == Decimal("0.000065")
        assert to_display(Decimal("0.000065"), CENTS) == Decimal("0.00")

    def test_display_does_not_mutate_the_underlying_value(self):
        cost = Cost(
            currency="USD",
            input_cost=Decimal("0.000065"),
            cached_input_cost=Decimal("0"),
            output_cost=Decimal("0"),
        )

        to_display(cost.total)

        assert cost.total == Decimal("0.000065")


class TestPriceLookup:
    @pytest.fixture
    def repository(self) -> InMemoryPriceRepository:
        return InMemoryPriceRepository(
            [
                price(model="m", input="1.00", effective_from=date(2026, 1, 1)),
                price(model="m", input="2.00", effective_from=date(2026, 6, 1)),
                price(model="m", input="3.00", effective_from=date(2026, 12, 1)),
            ]
        )

    async def test_uses_the_price_in_effect_on_the_date(self, repository):
        assert (await repository.price_for("m", date(2026, 3, 1))).input == Decimal("1")
        assert (await repository.price_for("m", date(2026, 8, 1))).input == Decimal("2")
        assert (await repository.price_for("m", date(2027, 1, 1))).input == Decimal("3")

    async def test_boundary_date_uses_the_new_price(self, repository):
        assert (await repository.price_for("m", date(2026, 6, 1))).input == Decimal("2")

    async def test_recomputing_the_past_gives_the_same_answer(self, repository):
        """The reason sheets are versioned at all."""
        first = await repository.price_for("m", date(2026, 3, 1))
        await repository.price_for("m", date(2027, 6, 1))
        again = await repository.price_for("m", date(2026, 3, 1))

        assert first.input == again.input == Decimal("1")

    async def test_a_date_before_any_recorded_price_raises(self, repository):
        with pytest.raises(PriceNotYetEffective):
            await repository.price_for("m", date(2025, 1, 1))

    async def test_unknown_model_raises_rather_than_costing_zero(self, repository):
        with pytest.raises(UnknownModelPrice):
            await repository.price_for("nope", date(2026, 8, 1))


class TestExactDecimalParsing:
    def test_json_floats_are_rejected(self):
        """0.1 as a JSON number is already imprecise by the time we see it."""
        with pytest.raises(ValueError, match="float"):
            ModelPrice(
                model="m",
                provider="p",
                currency="USD",
                effective_from=TODAY,
                input=0.1,  # ty: ignore[invalid-argument-type]
                output=Decimal("1"),
            )

    def test_strings_parse_exactly(self):
        assert ModelPrice(
            model="m",
            provider="p",
            currency="USD",
            effective_from=TODAY,
            input=Decimal("0.1"),
            output=Decimal("0.2"),
        ).input == Decimal("0.1")

    def test_negative_prices_are_rejected(self):
        with pytest.raises(ValueError):
            ModelPrice(
                model="m",
                provider="p",
                currency="USD",
                effective_from=TODAY,
                input=Decimal("-1"),
                output=Decimal("1"),
            )

    def test_unsupported_unit_is_rejected(self):
        with pytest.raises(ValueError, match="per_1m_tokens"):
            PriceSheet(
                provider="p",
                currency="USD",
                unit="per_1k_tokens",
                source="x",
                retrieved=TODAY,
                prices=[],
            )
