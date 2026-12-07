from __future__ import annotations

from pathlib import Path
from typing import Any

from hallucination.detection.api.report import DetectionReport
from hallucination.detection.backends.factory import create_backend
from hallucination.detection.calibration.bundle import (
    CalibrationArtifact,
    CalibrationBundle,
    CalibrationRegistry,
    load_calibration,
)
from hallucination.detection.core.results import DetectionExample, DetectionResult
from hallucination.detection.methods import (
    HIDDEN_METHODS,
    METHODS,
    SAMPLE_METHODS,
    TOKEN_METHODS,
    build_method,
)


class Detector:
    """Select a method and model; required backend capabilities follow the method."""

    def __init__(
        self,
        method: str,
        model: str | None = None,
        *,
        backend: Any = "hf",
        device: str | None = None,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        num_samples: int = 5,
        threshold: float = 0.5,
        nli: Any = None,
        embedding: Any = None,
        nli_model: str | None = None,
        embedding_model: str | None = None,
        judge: Any = None,
        evidence: Any = None,
        calibration: CalibrationArtifact | str | Path | dict | None = None,
        method_options: dict | None = None,
    ):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if isinstance(backend, str) and backend not in {
            "hf",
            "openai",
            "openai-compatible",
        }:
            raise ValueError("unknown model backend")
        if method in HIDDEN_METHODS and num_samples < 2:
            raise ValueError("hidden-state methods require at least two samples")
        if backend is None:
            raise ValueError("backend must be a transport name or backend object")
        self.method, self.model = method, model
        self.device = None if device == "auto" else device
        self.backend_source = backend
        self._backend = None if isinstance(backend, str) else backend
        self.api_base, self.api_key_env = api_base, api_key_env
        self.num_samples, self.threshold = num_samples, threshold
        self.calibration = (
            load_calibration(calibration) if calibration is not None else None
        )
        self.options = dict(
            nli=nli,
            embedding=embedding,
            nli_model=nli_model,
            embedding_model=embedding_model,
            judge=judge,
            evidence=evidence,
            method_options=method_options,
            num_samples=num_samples,
        )
        self._pipeline = None

    @property
    def backend(self):
        if self._backend is None:
            self._backend = create_backend(
                self.model,
                self.backend_source,
                device=self.device,
                api_base=self.api_base,
                api_key_env=self.api_key_env,
            )
        return self._backend

    def _require(self, capability):
        backend = self.backend
        if not callable(getattr(backend, capability, None)):
            raise ValueError(f"{self.method} requires backend capability {capability}")
        return backend

    def as_pipeline(self):
        if self._pipeline is None:
            backend = (
                self.backend
                if self.method
                in TOKEN_METHODS | HIDDEN_METHODS | {"p_true", "cove_detector"}
                else None
            )
            self._pipeline = build_method(
                self.method, backend=backend, device=self.device, **self.options
            )
            self._pipeline.threshold = self.threshold
        return self._pipeline

    def available_methods(self):
        return [self.method]

    def _apply_calibration(
        self,
        result: DetectionResult,
        calibration: CalibrationArtifact | str | Path | dict[str, Any] | None = None,
    ) -> None:
        artifact = (
            load_calibration(calibration)
            if calibration is not None
            else self.calibration
        )
        if artifact is None:
            return
        if isinstance(artifact, (CalibrationBundle, CalibrationRegistry)):
            matched = artifact.apply_result(result, default_threshold=self.threshold)
        else:  # pragma: no cover - load_calibration already validates this
            raise TypeError(f"unsupported calibration artifact: {type(artifact)!r}")
        if not matched:
            methods = sorted({score.method for score in result.method_scores})
            methods.extend(
                sorted(
                    {
                        score.method
                        for unit in result.units
                        for score in unit.method_scores
                    }
                )
            )
            raise ValueError(
                "the supplied calibration does not match any detected method; "
                f"available methods: {sorted(set(methods))}. Fit the calibrator on the same method "
                "and granularity, or use score_name='*' only when the score scale is shared."
            )
        result.metadata["calibration_applied"] = sorted(set(matched))

    def detect(
        self,
        prompt: str | None = None,
        *,
        response: str | None = None,
        samples: list[str] | None = None,
        claims: list[str] | None = None,
        units: list[str] | None = None,
        calibration=None,
        **generate_kwargs,
    ) -> DetectionReport:
        if prompt is None and response is None:
            raise ValueError("provide prompt or response")
        pipeline = self.as_pipeline()
        calls = 0
        if self.method in TOKEN_METHODS:
            if response is None:
                if not prompt:
                    raise ValueError("token generation requires prompt")
                example = self._require(
                    "generate_detection_example"
                ).generate_detection_example(prompt, **generate_kwargs)
                calls = 1
            else:
                if not prompt:
                    raise ValueError("scoring an existing answer requires prompt")
                example = self._require("score_response").score_response(
                    prompt, response
                )
        else:
            if response is None:
                response = self._require("generate").generate(prompt, **generate_kwargs)
                calls += 1
            if self.method in SAMPLE_METHODS and samples is None:
                if not prompt:
                    raise ValueError("provide samples or a prompt to generate them")
                samples = self._require("sample").sample(
                    prompt, self.num_samples, **generate_kwargs
                )
                calls += self.num_samples
            example = DetectionExample(
                prompt=prompt,
                response=response,
                samples=samples,
                claims=claims,
                units=units,
            )
            if self.method in HIDDEN_METHODS:
                if not prompt:
                    raise ValueError("hidden-state methods require prompt")
                example.hidden_states = self._require(
                    "generate_hidden_states"
                ).generate_hidden_states(
                    prompt, n_samples=self.num_samples, **generate_kwargs
                )
                calls += self.num_samples
        result = pipeline.detect(example)
        result.metadata.update(example.metadata)
        self._apply_calibration(result, calibration)
        result.metadata.update(
            {
                "method": self.method,
                "model": self.model,
                "prompt": prompt,
                "response": example.response,
            }
        )
        result.cost = {"generation_calls": calls}
        result.granularity = "sentence" if result.units else "response"
        return DetectionReport.from_result(
            result,
            prompt=prompt,
            response=example.response,
            samples=example.samples,
            metadata={"method": self.method, "model": self.model},
        )

    def detect_many(self, prompts: list[str], **kwargs) -> DetectionReport:
        if not prompts:
            raise ValueError("prompts must not be empty")
        reports = [self.detect(prompt, **kwargs) for prompt in prompts]
        return DetectionReport(
            results=[r.result for r in reports],
            prompts=list(prompts),
            responses=[r.responses[0] for r in reports],
            samples=[r.samples[0] for r in reports],
            metadata={"method": self.method, "model": self.model},
        )


def detect(
    prompt=None,
    *,
    method,
    model=None,
    backend="hf",
    response=None,
    detector_options=None,
    **generate_kwargs,
):
    """One-shot equivalent of Detector(...).detect(...)."""
    return Detector(method, model, backend=backend, **(detector_options or {})).detect(
        prompt, response=response, **generate_kwargs
    )
