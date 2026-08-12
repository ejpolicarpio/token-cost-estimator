from datetime import date, datetime

from pydantic import BaseModel, Field

from src.models.alerts import Alert
from src.models.money import Money
from src.models.pricing import Cost, ModelPrice, TokenUsage


class UsageEvent(BaseModel):
    """A request that has already run, reported for recording.

    `occurred_at` is optional and defaults to now at the service boundary, but
    a caller replaying a backlog should set it: prices are looked up against
    this timestamp, so a week-old request must be priced at the week-old rate.
    """

    request_id: str = Field(min_length=1, max_length=64, examples=["req_01H8XYZ"])
    endpoint: str = Field(min_length=1, max_length=255, examples=["/v1/summarise"])
    caller: str = Field(min_length=1, max_length=255, examples=["acme-corp"])
    model: str = Field(min_length=1, max_length=255, examples=["gpt-4o"])
    usage: TokenUsage
    status_code: int = Field(default=200, ge=100, le=599)
    occurred_at: datetime | None = None


class RecordedUsage(BaseModel):
    """A stored row, read back."""

    request_id: str
    endpoint: str
    caller: str
    model: str
    provider: str
    occurred_at: datetime
    status_code: int
    usage: TokenUsage
    currency: str
    input_rate: Money
    cached_input_rate: Money | None
    output_rate: Money
    price_effective_from: date
    cost: Cost

    @classmethod
    def build(
        cls,
        event: UsageEvent,
        price: ModelPrice,
        cost: Cost,
        occurred_at: datetime,
    ) -> RecordedUsage:
        return cls(
            request_id=event.request_id,
            endpoint=event.endpoint,
            caller=event.caller,
            model=price.model,
            provider=price.provider,
            occurred_at=occurred_at,
            status_code=event.status_code,
            usage=event.usage,
            currency=price.currency,
            input_rate=price.input,
            cached_input_rate=price.cached_input,
            output_rate=price.output,
            price_effective_from=price.effective_from,
            cost=cost,
        )


class RecordResponse(BaseModel):
    recorded: RecordedUsage
    # False when this request_id was already stored, so a retry is visibly a
    # no-op rather than looking like a fresh write.
    created: bool
    #: Thresholds crossed for the first time by this record. Empty on a replay.
    alerts: list[Alert] = []
