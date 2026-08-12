from decimal import Decimal

import pytest
from pydantic import BaseModel

from src.models.money import ExactMoney, Money, plain


class Wrapper(BaseModel):
    amount: Money


class Strict(BaseModel):
    amount: ExactMoney


class TestPlainFormatting:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            # numeric(20,12) hands zero back like this, and "0E-12" in a
            # response reads as a bug even though the arithmetic is right.
            ("0E-12", "0"),
            ("0.000000000000", "0"),
            ("0", "0"),
            # normalize() alone would turn these into 1E+2 and 1E+6.
            ("100", "100"),
            ("1000000", "1000000"),
            ("1E+2", "100"),
            # Trailing zeros from the operands are noise, not precision.
            ("12.50", "12.5"),
            ("2.500000", "2.5"),
            # Real precision is kept.
            ("0.000065", "0.000065"),
            ("0.007500000000", "0.0075"),
            ("-0.5", "-0.5"),
        ],
    )
    def test_never_uses_scientific_notation(self, value, expected):
        assert plain(Decimal(value)) == expected

    def test_value_is_unchanged_only_its_rendering(self):
        for value in ["0E-12", "12.50", "1E+2"]:
            assert Decimal(plain(Decimal(value))) == Decimal(value)


class TestSerialisation:
    def test_json_gets_a_plain_string(self):
        assert Wrapper(amount=Decimal("0E-12")).model_dump(mode="json") == {
            "amount": "0"
        }

    def test_python_still_gets_a_decimal(self):
        """when_used="json" only -- internal arithmetic must not see strings."""
        dumped = Wrapper(amount=Decimal("0E-12")).model_dump()

        assert isinstance(dumped["amount"], Decimal)

    def test_arithmetic_is_unaffected(self):
        wrapper = Wrapper(amount=Decimal("0.000065"))

        assert wrapper.amount * 1_000_000 == Decimal("65.000000")


class TestExactMoney:
    def test_rejects_a_float(self):
        with pytest.raises(ValueError, match="float"):
            Strict(amount=0.1)  # ty: ignore[invalid-argument-type]

    def test_accepts_a_string(self):
        assert Strict(amount=Decimal("0.1")).amount == Decimal("0.1")

    def test_also_serialises_plainly(self):
        assert Strict(amount=Decimal("2.500000")).model_dump(mode="json") == {
            "amount": "2.5"
        }
