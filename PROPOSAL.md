# Feature: Scoped Retrieval

"Scoped Retrieval"'s goal is to enhance TokenSmith’s query flexibility by allowing
users to specify the range of chapters the chatbot queries from.

The current methodology involves the following steps:
(1) Keeping a metadata table of each chunks
(2) Allow user to define retrieval scope
(3) Implement a post-filter to the retrieved chunk based on user’s choice of scope
(4) Run the generative model based on the filtered chunks

## Changes

1. `src/index_builder.py` - When indexing, added `chapter: chapter_num` to the metadata dict. `chapter_num` was already computed but was not originally included in the metadata dictionary.
2. `src/config.py`, `src/retriever.py` - Retriever now takes in `allowed_chapters` argument. Default is `None`, which means no chapter restrictions. The `filter_retriever_chunks` function is updated to do a post-filter on the retrieved chunks
3. `src/main.py`- added a `--chapters` argument. The user can input chapter as a list of comma separated integers `e.g. 1,3,4` to specify the scope of retrieval. If not provided, there is no scope restriction.
4. `tests/test_scoped_retrieval` - Unit tests to validate the correctness of implementation

## Setup

1. re-index the files to include chapter metadata
   `make run-index`
2. To test the correctness of code, run
   `pytest tests/test_scoped_retrieval.py -v -s --verbose-scoped-retrieval`
3. Manually interact with the chatbot with
   `python -m src.main chat --chapters 1,3 # restrict to chapters 1 and 3`

---

## Example

`python -m src.main chat --chapters 1`

```
[User]: What are some concurrency protocols?
[log]: No chunks to rerank. Returning empty list.
[AI]: I'm sorry, but I don't have enough information to answer that question.
```

`python -m src.main chat --chapters 18`

```
[User]: What are some concurrency protocols?
[AI]:
Some concurrency protocols include:
 1 Two-Phase Locking (2PL): This protocol ensures that transactions are serialized and conflict serializable. It involves two phases: a preparation phase where locks are
   acquired, and a commit phase where locks are released. 2PL is further divided into strict 2PL and rigorous 2PL. Strict 2PL requires that all locks be held until the
   transaction commits, while rigorous 2PL requires that all locks be held until the transaction commits and that all locks be held exclusively.
 2 Multiversion Concurrency Control (MCC): This protocol allows multiple versions of a data item to exist simultaneously. It is often combined with 2PL to provide both
   multiversion concurrency control and 2PL's benefits.
 ...
```

## Next Steps

1. Latency benchmark: compare retrieval time with and without --chapters to quantify post-filter overhead
2. Support mid-session scope changes (e.g. scope 1,3 as an in-chat command) without restarting
