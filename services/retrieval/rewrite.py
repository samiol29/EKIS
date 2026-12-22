"""Query rewriting, as in the 2025 notebook. It is a separate switch and it is not HyDE."""
PROMPT = (
    "Rewrite this search query so that it names specific terms a document about it would use. "
    "Keep the meaning. Output only the rewritten query on one line.\n\nQuery: {query}"
)


def rewrite(llm, query: str) -> str:
    return llm.generate(PROMPT.format(query=query), max_output_tokens=100).splitlines()[0].strip()
