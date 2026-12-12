from langchain_core.messages import HumanMessage

from app.llm import LLMBudget, get_llm
from scripts.smoke import run_smoke
from utils.security import sanitize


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
    print(sanitize(response.content))

    print("\nLLM calls used:", budget.calls)
    print("Remaining calls:", budget.remaining)

    print("\nToken usage:")
    print(sanitize(response.usage_metadata))


if __name__ == "__main__":
    run_smoke(main)
