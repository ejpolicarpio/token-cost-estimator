from collections.abc import Iterable
from typing import Protocol

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.models.budgets import Budget, Enforcement, Period, Scope, ScopeType
from src.models.tables import Budget as BudgetRow


class BudgetRepository(Protocol):
    async def for_request(
        self, caller: str, endpoint: str, model: str
    ) -> list[Budget]: ...

    async def add(self, budget: Budget) -> Budget: ...

    async def all(self) -> list[Budget]: ...


def _from_row(row: BudgetRow) -> Budget:
    return Budget(
        name=row.name,
        scope=Scope(type=ScopeType(row.scope_type), value=row.scope_value),
        period=Period(row.period),
        limit_amount=row.limit_amount,
        currency=row.currency,
        enforcement=Enforcement(row.enforcement),
        warn_at_ratio=row.warn_at_ratio,
    )


def _applies(budget: Budget, caller: str, endpoint: str, model: str) -> bool:
    """A budget applies when its scope names this request.

    A scope with no value covers every value of that dimension individually,
    so it always applies; one with a value applies only to that value.
    """
    if budget.scope.type is ScopeType.GLOBAL:
        return True

    if budget.scope.value is None:
        return True

    actual = {
        ScopeType.CALLER: caller,
        ScopeType.ENDPOINT: endpoint,
        ScopeType.MODEL: model,
    }[budget.scope.type]

    return budget.scope.value == actual


class PostgresBudgetRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def for_request(self, caller: str, endpoint: str, model: str) -> list[Budget]:
        async with self._session_factory() as session:
            # Narrow in SQL to the rows that could possibly match -- global
            # budgets, dimension-wide ones, and those naming this exact value --
            # rather than reading every budget on every check.
            statement = select(BudgetRow).where(
                or_(
                    BudgetRow.scope_type == ScopeType.GLOBAL.value,
                    BudgetRow.scope_value.is_(None),
                    (BudgetRow.scope_type == ScopeType.CALLER.value)
                    & (BudgetRow.scope_value == caller),
                    (BudgetRow.scope_type == ScopeType.ENDPOINT.value)
                    & (BudgetRow.scope_value == endpoint),
                    (BudgetRow.scope_type == ScopeType.MODEL.value)
                    & (BudgetRow.scope_value == model),
                )
            )

            rows = (await session.execute(statement)).scalars().all()

            return [_from_row(row) for row in rows]

    async def add(self, budget: Budget) -> Budget:
        async with self._session_factory() as session:
            session.add(
                BudgetRow(
                    name=budget.name,
                    scope_type=budget.scope.type.value,
                    scope_value=budget.scope.value,
                    period=budget.period.value,
                    enforcement=budget.enforcement.value,
                    limit_amount=budget.limit_amount,
                    currency=budget.currency,
                    warn_at_ratio=budget.warn_at_ratio,
                )
            )
            await session.commit()

        return budget

    async def all(self) -> list[Budget]:
        async with self._session_factory() as session:
            rows = (await session.execute(select(BudgetRow))).scalars().all()

            return [_from_row(row) for row in rows]


class InMemoryBudgetRepository:
    def __init__(self, budgets: Iterable[Budget] = ()) -> None:
        self.budgets: list[Budget] = list(budgets)

    async def for_request(self, caller: str, endpoint: str, model: str) -> list[Budget]:
        return [b for b in self.budgets if _applies(b, caller, endpoint, model)]

    async def add(self, budget: Budget) -> Budget:
        self.budgets.append(budget)

        return budget

    async def all(self) -> list[Budget]:
        return list(self.budgets)
