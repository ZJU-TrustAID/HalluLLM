from __future__ import annotations

from hallullm.detection.backends.hf_whitebox import HuggingFaceWhiteBoxBackend
from hallullm.detection.core.results import DetectionResult
from hallullm.detection.pipelines.ensemble import DetectionPipeline
from hallullm.detection.whitebox.entropy import TokenEntropyScorer
from hallullm.detection.whitebox.token_probability import LNTPScorer, MTPScorer
from hallullm.detection.whitebox.tokens import TokenFilter


def build_whitebox_generation_pipeline(
    *,
    include_entropy: bool = True,
    threshold: float = 0.5,
    token_filter: TokenFilter | None = None,
) -> DetectionPipeline:
    selected_filter = token_filter if token_filter is not None else TokenFilter(skip_special=True)
    scorers = [MTPScorer(selected_filter), LNTPScorer(selected_filter)]
    if include_entropy:
        scorers.append(TokenEntropyScorer())
    return DetectionPipeline(scorers, threshold=threshold)


class WhiteBoxGenerationPipeline(DetectionPipeline):
    def __init__(
        self,
        backend: HuggingFaceWhiteBoxBackend,
        *,
        include_entropy: bool = True,
        threshold: float = 0.5,
        token_filter: TokenFilter | None = None,
        method: str | None = None,
    ) -> None:
        selected_filter = token_filter if token_filter is not None else TokenFilter(skip_special=True)
        scorers = [MTPScorer(selected_filter), LNTPScorer(selected_filter)]
        if include_entropy:
            scorers.append(TokenEntropyScorer())
        if method is not None:
            scorers = [scorer for scorer in scorers if scorer.name == method]
            if not scorers:
                raise ValueError(f"unsupported white-box method: {method}")
        super().__init__(scorers, threshold=threshold)
        self.backend = backend
        self.token_filter = selected_filter

    def detect_prompt(self, prompt: str, **generate_kwargs: object) -> DetectionResult:
        example = self.backend.generate_detection_example(prompt, **generate_kwargs)
        result = self.detect(example)
        result.metadata.update(example.metadata)
        result.metadata["prompt"] = prompt
        result.metadata["response"] = example.response
        return result
