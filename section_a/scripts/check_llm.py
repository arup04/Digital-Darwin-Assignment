import asyncio

from langchain_core.messages import HumanMessage

from app.llm import get_llm, LLMBudget


async def main():

    llm = get_llm()

    budget = LLMBudget()

    response = await budget.invoke(
        llm,
        [
            HumanMessage(
                content="Explain KYC in one sentence."
            )
        ],
    )

    print("\nLLM response:")
    print(response.content)

    print("\nLLM calls used:", budget.calls)
    print("Remaining calls:", budget.remaining)

    print("\nToken usage:")
    print(response.usage_metadata)


if __name__ == "__main__":
    asyncio.run(main())