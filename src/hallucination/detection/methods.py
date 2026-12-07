"""Shared method configuration for single-answer detection and benchmarks."""

from hallucination.detection.blackbox.exact_match import ExactMatchConsistencyScorer
from hallucination.detection.pipelines.ensemble import DetectionPipeline
from hallucination.detection.pipelines.short_answer import BlackBoxSamplingPipeline
from hallucination.detection.whitebox.entropy import TokenEntropyScorer
from hallucination.detection.whitebox.token_probability import LNTPScorer, MTPScorer

METHODS = (
    "mtp",
    "lntp",
    "token_entropy",
    "exact_match_consistency",
    "response_cosine_consistency",
    "response_semantic_entropy",
    "selfcheck_ngram",
    "selfcheck_nli",
    "selfcheck_bertscore",
    "eigenscore",
    "effective_rank",
    "p_true",
    "cove_detector",
    "llm_judge",
    "llm_panel",
    "factscore",
)

TOKEN_METHODS = {"mtp", "lntp", "token_entropy"}
SAMPLE_METHODS = {
    "exact_match_consistency",
    "response_cosine_consistency",
    "response_semantic_entropy",
    "selfcheck_ngram",
    "selfcheck_nli",
    "selfcheck_bertscore",
}
HIDDEN_METHODS = {"eigenscore", "effective_rank"}


class WhiteBoxAnswerPipeline(DetectionPipeline):
    def __init__(self, backend, scorer):
        super().__init__([scorer])
        self.backend = backend

    def detect(self, example):
        if not example.prompt:
            raise ValueError("white-box answer scoring requires prompt")
        if example.token_logprobs is not None:
            scored = example
        else:
            if not callable(getattr(self.backend, "score_response", None)):
                raise ValueError(
                    "existing-answer token scoring requires backend capability score_response"
                )
            scored = self.backend.score_response(example.prompt, example.response)
        result = super().detect(scored)
        result.metadata.update(scored.metadata)
        return result


class SentenceOnlyPipeline(BlackBoxSamplingPipeline):
    def __init__(self, scorer):
        super().__init__(None, sentence_scorers=[scorer])
        self.scorers = []

    def detect(self, example):
        result = super().detect(example)
        if not result.units:
            raise ValueError("sentence detection requires non-empty sentence units")
        result.risk = sum(unit.risk for unit in result.units) / len(result.units)
        result.score = 1 - result.risk
        result.is_hallucinated = result.risk >= self.threshold
        return result


class HiddenAnswerPipeline(DetectionPipeline):
    def __init__(self, backend, scorer, num_samples):
        super().__init__([scorer])
        self.backend, self.num_samples = backend, num_samples

    def detect(self, example):
        if example.hidden_states is None:
            if not example.prompt:
                raise ValueError("hidden-state scoring requires prompt")
            from dataclasses import replace

            example = replace(
                example,
                hidden_states=self.backend.generate_hidden_states(
                    example.prompt, n_samples=self.num_samples
                ),
            )
        return super().detect(example)


def build_method(
    method,
    *,
    model=None,
    device=None,
    nli_model=None,
    embedding_model=None,
    backend=None,
    nli=None,
    embedding=None,
    judge=None,
    evidence=None,
    method_options=None,
    num_samples=5,
):
    options = dict(method_options or {})
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if (
        backend is None
        and model
        and method in TOKEN_METHODS | HIDDEN_METHODS | {"p_true", "cove_detector"}
    ):
        from hallucination.detection.backends.factory import create_backend

        backend = create_backend(model, device=device)
    if method in {"mtp", "lntp", "token_entropy"}:
        if backend is None:
            raise ValueError("white-box detection requires model or backend")
        scorer = {
            "mtp": MTPScorer,
            "lntp": LNTPScorer,
            "token_entropy": TokenEntropyScorer,
        }[method](**options)
        return WhiteBoxAnswerPipeline(backend, scorer)
    if method == "factscore" and evidence is None:
        raise ValueError("factscore requires an evidence corpus")
    if (
        method
        in {"response_semantic_entropy", "selfcheck_nli", "cove_detector", "factscore"}
        and nli is None
    ):
        nli_model = nli_model or "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
        from hallucination.detection.backends.nli import BidirectionalNLIBackend

        nli = BidirectionalNLIBackend(nli_model, device=device)
    if method == "exact_match_consistency":
        return DetectionPipeline([ExactMatchConsistencyScorer(**options)])
    if method == "response_semantic_entropy":
        from hallucination.detection.blackbox.response_semantic_entropy import (
            ResponseSemanticEntropyScorer,
        )

        return DetectionPipeline([ResponseSemanticEntropyScorer(nli, **options)])
    if method == "response_cosine_consistency":
        embedding_model = (
            embedding_model
            or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        from hallucination.detection.backends.embeddings import (
            SentenceTransformerEmbeddingBackend,
        )
        from hallucination.detection.blackbox.response_cosine import (
            ResponseCosineConsistencyScorer,
        )

        return DetectionPipeline(
            [
                ResponseCosineConsistencyScorer(
                    embedding
                    or SentenceTransformerEmbeddingBackend(
                        embedding_model, device=device
                    ),
                    **options,
                )
            ]
        )
    if method in HIDDEN_METHODS:
        from hallucination.detection.whitebox.effective_rank import EffectiveRankScorer
        from hallucination.detection.whitebox.eigenscore import EigenScoreScorer

        if backend is None or not callable(
            getattr(backend, "generate_hidden_states", None)
        ):
            raise ValueError(
                f"{method} requires backend capability generate_hidden_states"
            )
        return HiddenAnswerPipeline(
            backend,
            {"eigenscore": EigenScoreScorer, "effective_rank": EffectiveRankScorer}[
                method
            ](**options),
            num_samples,
        )
    if method in {"p_true", "cove_detector"}:
        if backend is None:
            raise ValueError("this method requires a generation backend")
        from hallucination.detection.blackbox.cove import CoVeScorer
        from hallucination.detection.whitebox.p_true import PTrueScorer

        scorer = (
            PTrueScorer(backend, **options)
            if method == "p_true"
            else CoVeScorer(backend, nli=nli, **options)
        )
        return DetectionPipeline([scorer])
    if method in {"llm_judge", "llm_panel"}:
        if judge is None:
            raise ValueError("an independent judge backend is required")
        from hallucination.detection.judges import LLMJudgeScorer, LLMPanelScorer

        scorer = (
            LLMJudgeScorer(judge, **options)
            if method == "llm_judge"
            else LLMPanelScorer(judge)
        )
        return DetectionPipeline([scorer])
    if method == "factscore":
        if evidence is None:
            raise ValueError("factscore requires an evidence corpus")
        from hallucination.detection.evidence import (
            FActScoreScorer,
            LocalCorpusRetriever,
            NLIEvidenceVerifier,
        )
        from hallucination.detection.pipelines import EvidenceVerificationPipeline

        return EvidenceVerificationPipeline(
            FActScoreScorer(
                NLIEvidenceVerifier(nli),
                retriever=LocalCorpusRetriever(evidence),
                **options,
            )
        )
    if method == "selfcheck_nli":
        from hallucination.detection.blackbox.selfcheck_nli import SelfCheckNLIScorer

        scorer = SelfCheckNLIScorer(nli, **options)
    elif method == "selfcheck_ngram":
        from hallucination.detection.blackbox.selfcheck_ngram import (
            SelfCheckNgramScorer,
        )

        scorer = SelfCheckNgramScorer(**options)
    elif method == "selfcheck_bertscore":
        from hallucination.detection.backends.embeddings import (
            BERTScoreSimilarityBackend,
        )
        from hallucination.detection.blackbox.selfcheck_bertscore import (
            SelfCheckBERTScoreScorer,
        )

        embedding_model = embedding_model or "roberta-large"
        scorer = SelfCheckBERTScoreScorer(
            embedding
            or BERTScoreSimilarityBackend(
                model_type=embedding_model, device=device, rescale_with_baseline=False
            ),
            **options,
        )
    else:
        raise ValueError(f"unsupported benchmark method: {method}")
    return SentenceOnlyPipeline(scorer)
