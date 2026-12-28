"""Drift detection for LLM behavior over time."""

from __future__ import annotations

import functools
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

# Baseline names become file names, so they must not be able to escape the directory.
# Capped so that the name plus a temp-file suffix stays under the usual 255-byte limit.
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
# Windows treats these as devices, whatever the extension ("CON.json").
_DEVICE_NAME = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", re.IGNORECASE)


def _validate_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not _SAFE_NAME.fullmatch(name)
        or ".." in name
        or _DEVICE_NAME.fullmatch(name)
    ):
        raise ValueError(
            f"Invalid baseline name {name!r}. Use up to 200 letters, digits, '.', '_' or '-' "
            "(starting with a letter or digit); path separators and Windows device names "
            "such as CON are not allowed."
        )
    return name


class DriftBaseline(BaseModel):
    """Stored baseline for drift comparison."""

    name: str
    model_name: str
    model_version: str
    outputs: list[str]
    embeddings: list[list[float]] = []
    max_outputs: int = 20
    metadata: dict[str, Any] = {}


class DriftResult(BaseModel):
    """Result of a drift comparison."""

    baseline_name: str
    drift_score: float
    threshold: float
    passed: bool
    details: str = ""
    contradiction_score: float | None = None


class DriftTest:
    """Drift detection for LLM outputs.

    Saves baseline behavior and compares future runs against it.
    Designed for CI pipelines to catch silent model regressions.

    Every call of a ``@DriftTest.baseline`` function *appends* its output to the
    named baseline (a ring buffer capped at ``max_outputs``); it does not only
    record on the first run. ``compare`` scores a new output against the most
    similar stored output, then checks that it doesn't contradict it.
    """

    DEFAULT_DIR = Path(".llm_behave_baselines")

    @staticmethod
    def baseline(
        save_as: str,
        baseline_dir: str | Path | None = None,
        max_outputs: int = 20,
    ) -> Callable:
        """Decorator that saves test output as a baseline.

        Args:
            save_as: Name for this baseline.
            baseline_dir: Directory to store baselines. Defaults to .llm_behave_baselines/
            max_outputs: Maximum outputs to retain (ring buffer). Defaults to 20.
                If a baseline already exists, this value replaces its stored limit.
        """
        _validate_name(save_as)
        storage = Path(baseline_dir) if baseline_dir else DriftTest.DEFAULT_DIR

        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                result = func(*args, **kwargs)
                DriftTest._save_baseline(save_as, result, storage, max_outputs)
                return result

            wrapper._drift_baseline_name = save_as  # type: ignore[attr-defined]
            return wrapper

        return decorator

    @staticmethod
    def compare(
        baseline_name: str,
        current_output: str,
        threshold: float = 0.8,
        baseline_dir: str | Path | None = None,
        contradiction_threshold: float | None = 0.9,
    ) -> DriftResult:
        """Compare current output against a saved baseline.

        Similarity alone misses reversals: "you cannot get a refund" is about 0.97 similar
        to "you can get a refund". So an output that is similar enough must also agree
        with at least one of the stored outputs it resembles.

        Args:
            baseline_name: Name of the saved baseline.
            current_output: Current LLM output to compare.
            threshold: Minimum similarity score (0-1). Below = drift detected.
            baseline_dir: Directory where baselines are stored.
            contradiction_threshold: NLI contradiction probability (0-1) that counts as
                drift. None turns the check off and compares similarity only.

        Returns:
            DriftResult with pass/fail and drift score.
        """
        _validate_name(baseline_name)
        storage = Path(baseline_dir) if baseline_dir else DriftTest.DEFAULT_DIR
        baseline = DriftTest._load_baseline(baseline_name, storage)

        if baseline is None:
            raise FileNotFoundError(
                f"No baseline '{baseline_name}' found in {storage}. "
                "Run the baseline test first to create it."
            )

        from llm_behave.engines.semantic import get_semantic_engine

        engine = get_semantic_engine()

        if baseline.model_name != engine.model_name:
            raise ValueError(
                f"Baseline '{baseline_name}' was recorded with model "
                f"'{baseline.model_name}', but the current model is "
                f"'{engine.model_name}'. Scores are not comparable across models -- "
                "delete the baseline file and re-run the baseline test."
            )

        import numpy as np

        if len(baseline.embeddings) == len(baseline.outputs) and baseline.embeddings:
            # Reuse stored embeddings: only the current output needs encoding
            current = engine.encode(current_output)
            stored = np.asarray(baseline.embeddings)
            norms = np.linalg.norm(stored, axis=1) * np.linalg.norm(current)
            dots = stored @ current
            scores = np.divide(dots, norms, out=np.zeros_like(dots), where=norms != 0)
            max_score = float(scores.max())
        else:
            # Legacy baseline without embeddings
            scores = np.asarray([engine.similarity(current_output, b) for b in baseline.outputs])
            max_score = float(scores.max()) if len(scores) else 0.0

        passed = max_score >= threshold
        contradiction_score: float | None = None
        if passed and contradiction_threshold is not None:
            similar = [
                baseline.outputs[i] for i in np.argsort(scores)[::-1] if scores[i] >= threshold
            ]
            contradiction_score, old, new = DriftTest._least_conflict(
                similar, current_output, contradiction_threshold
            )
            if contradiction_score >= contradiction_threshold:
                return DriftResult(
                    baseline_name=baseline_name,
                    drift_score=max_score,
                    threshold=threshold,
                    passed=False,
                    details=f"Drift detected! Output contradicts the baseline "
                    f"(contradiction score {contradiction_score:.3f} >= "
                    f"{contradiction_threshold}).\n  Baseline: {old[:200]}\n"
                    f"  Current:  {new[:200]}",
                    contradiction_score=contradiction_score,
                )

        return DriftResult(
            baseline_name=baseline_name,
            drift_score=max_score,
            threshold=threshold,
            passed=passed,
            details=f"Max similarity to baseline: {max_score:.3f}"
            if passed
            else f"Drift detected! Max similarity {max_score:.3f} < threshold {threshold}",
            contradiction_score=contradiction_score,
        )

    @staticmethod
    def _least_conflict(
        outputs: list[str], current: str, threshold: float
    ) -> tuple[float, str, str]:
        """The weakest conflict between `current` and any of `outputs`.

        Stops at the first stored output that agrees, so the usual cost is one check.
        """
        if current in outputs:
            return 0.0, "", ""

        from llm_behave.engines.consistency import strongest_conflict

        least = (1.0, "", "")
        for output in outputs:
            conflict = strongest_conflict(output, current)
            if conflict[0] < threshold:
                return conflict
            if conflict[0] <= least[0]:
                least = conflict
        return least

    @staticmethod
    def _save_baseline(name: str, output: Any, directory: Path, max_outputs: int = 20) -> None:
        _validate_name(name)
        directory.mkdir(parents=True, exist_ok=True)
        filepath = directory / f"{name}.json"

        from llm_behave.engines.semantic import get_semantic_engine

        engine = get_semantic_engine()
        text = str(output)
        existing = DriftTest._load_baseline(name, directory)

        if existing:
            if len(existing.embeddings) != len(existing.outputs):
                # Legacy baseline without aligned embeddings: rebuild them once
                existing.embeddings = [engine.encode(o).tolist() for o in existing.outputs]
            existing.max_outputs = max_outputs
            existing.outputs.append(text)
            existing.embeddings.append(engine.encode(text).tolist())
            existing.outputs = existing.outputs[-max_outputs:]
            existing.embeddings = existing.embeddings[-max_outputs:]
            data = existing.model_dump()
        else:
            data = DriftBaseline(
                name=name,
                model_name=engine.model_name,
                model_version=engine.model_version,
                outputs=[text],
                embeddings=[engine.encode(text).tolist()],
                max_outputs=max_outputs,
            ).model_dump()

        # Write to a temp file then rename, so a crash can't leave a half-written baseline
        fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=f".{name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            os.replace(tmp_name, filepath)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    @staticmethod
    def _load_baseline(name: str, directory: Path) -> DriftBaseline | None:
        _validate_name(name)
        filepath = directory / f"{name}.json"
        if not filepath.exists():
            return None
        try:
            data = json.loads(filepath.read_text(encoding="utf-8"))
            return DriftBaseline(**data)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise ValueError(
                f"Baseline file {filepath} is corrupt or not a valid baseline "
                f"({type(exc).__name__}). Delete it and re-run the baseline test."
            ) from exc
