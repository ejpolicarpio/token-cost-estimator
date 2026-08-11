from fastapi import APIRouter

from src.dependencies.common import ClockDep, PriceRepositoryDep
from src.models.pricing import PriceRequest, PriceResponse
from src.services.pricing import cost_of, to_display

router = APIRouter(tags=["pricing"])


@router.post("/price")
async def price(
    request: PriceRequest, prices: PriceRepositoryDep, clock: ClockDep
) -> PriceResponse:
    at = request.as_of or clock.today()
    model_price = await prices.price_for(request.model, at)
    cost = cost_of(request.usage, model_price)

    return PriceResponse(
        model=model_price.model,
        provider=model_price.provider,
        as_of=at,
        effective_from=model_price.effective_from,
        source=model_price.source,
        usage=request.usage,
        cost=cost,
        total_display=to_display(cost.total),
    )
