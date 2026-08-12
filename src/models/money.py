from decimal import Decimal
from typing import Annotated, Any

from pydantic import BeforeValidator, PlainSerializer


def reject_float(value: Any) -> Any:
    """A JSON float has already lost precision by the time it reaches us:
    Decimal(0.1) is 0.1000000000000000055511151231257827. Money is stored as
    strings so this never happens, and this refuses the mistake loudly."""
    if isinstance(value, float):
        raise ValueError(
            f"price {value!r} arrived as a float; store money as a string in JSON"
        )

    return value


def plain(value: Decimal) -> str:
    """Serialise without an exponent.

    numeric(20,12) hands back zero as Decimal('0E-12'), which is exactly zero
    and renders as "0E-12" -- correct arithmetic, unreadable output.

    normalize() strips the trailing zeros but introduces the opposite problem:
    it turns 100 into 1E+2. Formatting with 'f' afterwards expands that back,
    so the pair covers both ends.
    """
    return format(value.normalize(), "f")


#: Serialised plainly, but still a Decimal in Python -- when_used="json" keeps
#: arithmetic and test comparisons working on the real type.
Money = Annotated[Decimal, PlainSerializer(plain, return_type=str, when_used="json")]

#: Money that must not arrive as a float. For values parsed from price sheets.
ExactMoney = Annotated[
    Decimal,
    BeforeValidator(reject_float),
    PlainSerializer(plain, return_type=str, when_used="json"),
]
