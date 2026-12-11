from unittest.mock import AsyncMock

import pytest

from app.llm import LLMBudget, LLMCallLimitError


def test_initial_budget():

    budget = LLMBudget()

    assert budget.calls == 0
    assert budget.remaining == 10


@pytest.mark.asyncio
async def test_call_count():

    budget = LLMBudget()

    model = AsyncMock()

    model.ainvoke.return_value = "Test response"

    result = await budget.invoke(
        model,
        ["Test message"],
    )

    assert result == "Test response"
    assert budget.calls == 1
    assert budget.remaining == 9


@pytest.mark.asyncio
async def test_maximum_call_limit():

    budget = LLMBudget()

    model = AsyncMock()

    for _ in range(10):

        await budget.invoke(
            model,
            ["Test message"],
        )

    assert budget.remaining == 0

    with pytest.raises(LLMCallLimitError):

        await budget.invoke(
            model,
            ["Another message"],
        )

    assert model.ainvoke.call_count == 10


@pytest.mark.asyncio
async def test_failed_call_consumes_budget():

    budget = LLMBudget()

    model = AsyncMock()

    model.ainvoke.side_effect = RuntimeError(
        "API failure"
    )

    with pytest.raises(RuntimeError):

        await budget.invoke(
            model,
            ["Test message"],
        )

    assert budget.calls == 1
    assert budget.remaining == 9