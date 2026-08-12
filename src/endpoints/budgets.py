from fastapi import APIRouter, status

from src.dependencies.common import BudgetRepositoryDep, BudgetServiceDep
from src.models.budgets import Budget, BudgetCheckRequest, BudgetDecision

router = APIRouter(tags=["budgets"], prefix="/budgets")


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_budget(budget: Budget, budgets: BudgetRepositoryDep) -> Budget:
    return await budgets.add(budget)


@router.get("")
async def list_budgets(budgets: BudgetRepositoryDep) -> list[Budget]:
    return await budgets.all()


@router.post("/check")
async def check_budget(
    request: BudgetCheckRequest, service: BudgetServiceDep
) -> BudgetDecision:
    """Would this request breach a budget? Answered before it runs.

    Advisory: this service is not in the request path, so the caller decides
    what to do with a deny.
    """
    return await service.check(
        caller=request.caller,
        endpoint=request.endpoint,
        model=request.model,
        messages=request.messages,
        max_tokens=request.max_tokens,
        expected_completion_tokens=request.expected_completion_tokens,
    )
