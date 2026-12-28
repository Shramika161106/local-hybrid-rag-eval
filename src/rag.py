from src.llm import LocalLLM
from src.retriever import HybridRetriever


SYSTEM_RULES = (
    "Answer strictly from the provided syllabus context. "
    "Cite sources as [source p.X]. If the answer is not in the context, say you don't know."
)


class RagPipeline:
    def __init__(self, source_filter: str | None = None) -> None:
        self.retriever = HybridRetriever()
        self.llm = LocalLLM()
        self.source_filter = source_filter

    def answer(self, query: str, top_k: int = 4) -> dict:
        hits = self.retriever.search(
            query=query,
            top_k=top_k,
            source_filter=self.source_filter,
        )

        context_blocks = []
        citations = []
        for h in hits:
            m = h["metadata"]
            tag = f"[{m['source']} p.{m['page']}]"
            citations.append(
                {
                    "source": m["source"],
                    "page": m["page"],
                    "chunk_id": m["chunk_id"],
                    "rrf_score": h["rrf_score"],
                }
            )
            context_blocks.append(f"{tag} {h['text']}")

        context_text = "\n\n".join(context_blocks)
        prompt = (
            f"{SYSTEM_RULES}\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\nAnswer:"
        )

        response = self.llm.generate(prompt)
        return {
            "query": query,
            "backend": self.llm.backend,
            "llm_status": self.llm.status_reason,
            "answer": response,
            "citations": citations,
        }


if __name__ == "__main__":
    rag = RagPipeline(source_filter="CSE(AIML)_NEP_SEM V-VI.pdf")
    res = rag.answer("List the core subjects in Semester V or VI.")
    print("Backend:", res["backend"], "|", res["llm_status"])
    print("Answer:\n", res["answer"])
    print("Citations:", res["citations"])