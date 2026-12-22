"""python -m services.retrieval build | check | search "query" [--hyde] | chunks <doc id> | remove <doc id>"""
import argparse
import sys

from .index import IndexMismatchError
from .pipeline import SearchService


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m services.retrieval")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="rebuild the index from documents.json")
    sub.add_parser("check", help="verify the index matches documents.json")
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--method", choices=["vector", "bm25", "hybrid"], default=None,
                        help="default: the searches switched on in the settings")
    search.add_argument("--hyde", action="store_true", help="write a passage with the LLM and search near it")
    ask = sub.add_parser("answer", help="cited answer; needs an API key, else lists excerpts")
    ask.add_argument("query")
    ask.add_argument("--hyde", action="store_true")
    chunks = sub.add_parser("chunks", help="show the chunks of one document")
    chunks.add_argument("doc", help="start of a document ID")
    chunks.add_argument("--limit", type=int, default=3)
    remove = sub.add_parser("remove", help="delete a document and its chunks")
    remove.add_argument("doc_id")
    args = parser.parse_args(argv)
    service = SearchService()
    if getattr(args, "hyde", False):
        service.settings.hyde = True
    try:
        if args.command == "build":
            service.rebuild()
        else:
            service.load()
    except IndexMismatchError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if args.command in ("build", "check"):
        print("OK: {documents} documents, {chunks} chunks, {vectors} vectors".format(**service.status()))
    elif args.command == "search":
        results, steps = service.search_with_steps(args.query, args.top_k, method=args.method)
        if args.hyde:
            print(f"hyde: {steps['hyde']}  (model {service.settings.llm_model}, "
                  f"API calls {service.llm.calls}, cache hits {service.llm.cache_hits})")
            for passage in steps["passages"]:
                print(f"passage ({service.embedder.count_tokens(passage)} embedding tokens): {passage}")
        for r in results:
            print(f"{r.rank}. {r.score:8.3f}  {r.chunk_id[:8]}:{r.chunk_id.split(':')[-1]}  {r.metadata['filename']}")
            print("     " + " ".join(r.text.split())[:100])
    elif args.command == "answer":
        from .agents import Answerer
        from .answer import as_text

        result = Answerer(service).answer(args.query)
        print(f"response_type: {result['response_type']}  model: {result['llm_model']}  steps: {result['query_steps']}")
        if result["detail"]:
            print(f"detail: {result['detail']}")
        print(as_text(result))
        for c in result["citations"]:
            print(f"  [{c['chunk_id']}] {c['title']}" + (f", {c['section']}" if c["section"] else ""))
        if result["rejected_citations"]:
            print(f"rejected citations: {result['rejected_citations']}")
    elif args.command == "chunks":
        found = [c for c in service._index.chunks if c.doc_id.startswith(args.doc)]
        print(f"{len(found)} chunks")
        for c in found[: args.limit]:
            tokens = service.embedder.count_tokens(c.embed_text)
            print(f"--- #{c.position} tokens={tokens} chars {c.start}-{c.end} section={c.section!r}\n{c.text}")
    elif args.command == "remove":
        print("removed" if service.remove_document(args.doc_id) else "no such document")
    return 0


if __name__ == "__main__":
    sys.exit(main())
