"""A refused API call must not be reported as an ontology rejection.

The two failures have opposite fixes: an ontology reject means the schema
threw a triple out, a call failure means the section was never read at all.
They travel in the same `Extraction.rejected` list and are told apart only by
the `llm: ` prefix that `extract_window` stamps on failures — so this pins the
prefix at both ends. Change it in one place without the other and a rate-limited
run silently looks like a strict-schema run again.

Run:  python -m backend.tests.test_report_split
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.extraction import extractor  # noqa: E402
from backend.app.graph import pipeline  # noqa: E402

PREFIX = "llm: "


def test_extractor_stamps_the_prefix() -> None:
    source = inspect.getsource(extractor.extract_window)
    assert f'f"{PREFIX}' in source or f"f'{PREFIX}" in source, (
        f"extract_window no longer stamps {PREFIX!r} on a failed call; "
        "pipeline.build_document splits the report on that prefix"
    )
    print(f"  extractor stamps {PREFIX!r}")


def test_pipeline_splits_on_the_prefix() -> None:
    source = inspect.getsource(pipeline.build_document)
    assert f'startswith("{PREFIX}")' in source, (
        f"build_document no longer splits on {PREFIX!r}; call failures would "
        "be counted as rejected_by_ontology"
    )
    print(f"  pipeline splits on {PREFIX!r}")


def test_split_partitions_every_entry() -> None:
    rejected = [
        "llm: groq: RateLimitError: Error code: 429",
        "Python TRAINED_ON San Francisco: illegal target type",
        "llm: timed out",
        "unknown relation MENTIONS",
    ]
    failures = [r for r in rejected if r.startswith(PREFIX)]
    ontology = [r for r in rejected if not r.startswith(PREFIX)]

    assert len(failures) == 2, failures
    assert len(ontology) == 2, ontology
    # No entry may be lost or double-counted: the report's two numbers have to
    # add back up to the list they came from.
    assert len(failures) + len(ontology) == len(rejected)
    print(f"  {len(rejected)} entries partition into {len(failures)} failed, {len(ontology)} rejected")


if __name__ == "__main__":
    for check in (test_extractor_stamps_the_prefix,
                  test_pipeline_splits_on_the_prefix,
                  test_split_partitions_every_entry):
        check()
    print("ok")
