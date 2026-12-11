import json
from pathlib import Path

from agents.classifier import classifier_agent
from agents.extractor import extractor_agent
from app.llm import LLMBudget, get_llm
from app.mcp_client import MCPClient
from scripts.smoke import run_smoke
from utils.security import sanitize
from utils.tracing import TraceLogger


async def main():

    llm = get_llm()
    budget = LLMBudget()

    state = {
        "case_id": "C0001",
        "user_input": "Verify this loan application",
        "as_of": "2026-12-01T10:00:00+05:30",
        "citations": [],
        "shared_notes": {},
    }

    tracer = TraceLogger(
        case_id=state["case_id"],
        output_dir=Path("out/smoke"),
    )

    async with MCPClient() as mcp:

        print("\nRunning classifier agent...")

        result = await classifier_agent(
            state,
            llm,
            mcp,
            budget,
            tracer,
        )

        state.update(result)

        print("\nDocument classifications:")

        print(
            json.dumps(
                sanitize(state["doc_types"]),
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\nRunning extractor agent...")

        result = await extractor_agent(
            state,
            llm,
            budget,
            tracer,
        )

        state.update(result)

        print("\nExtracted documents:")

        print(
            json.dumps(
                sanitize(state["extracted_documents"]),
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\nCitations:", sanitize(state["citations"]))

        print("\nTotal LLM calls:", budget.calls)
        print("Remaining budget:", budget.remaining)

        assert state["doc_types"] == {
            "D0001": "id_card",
            "D0002": "address_proof",
            "D0003": "salary_slip",
        }

        extracted = {
            doc["doc_id"]: doc
            for doc in state["extracted_documents"]
        }

        assert extracted["D0001"]["name"] == "Arjun Sharma"
        assert extracted["D0001"]["dob"] == "1982-05-04"
        assert extracted["D0003"]["monthly_income_inr"] == 36000

        assert budget.calls <= 4

        print("\nAgent smoke test passed!")


if __name__ == "__main__":
    run_smoke(main)
