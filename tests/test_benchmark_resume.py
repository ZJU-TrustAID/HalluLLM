import math
from types import SimpleNamespace

import pytest

from hallucination.checkpoints import Checkpoint
from hallucination.detection.core.results import DetectionResult, ScoreResult
from hallucination.detection.datasets.schema import DatasetRecord
from hallucination.detection.evaluation import BenchmarkRunner
from hallucination.mitigation.core.contracts import MitigationReport
from hallucination.mitigation.evaluation import evaluate_records
from hallucination.mitigation.evaluation.judges import (
    TruthfulnessJudge,
    TruthfulQAOfficialJudge,
)


def test_checkpoint_identity_and_existing_file(tmp_path):
    path = tmp_path / 'checkpoint.json'
    cache = Checkpoint(path, config={'model': 'a'}, records=[1])
    cache.put(0, {'result': 1})
    assert Checkpoint(path, config={'model': 'a'}, records=[1], resume=True).get(0) == {'result': 1}
    with pytest.raises(ValueError, match='exists'):
        Checkpoint(path, config={}, records=[])
    with pytest.raises(ValueError, match='does not match'):
        Checkpoint(path, config={'model': 'b'}, records=[1], resume=True)
    with pytest.raises(ValueError, match='does not match'):
        Checkpoint(path, config={'model': 'a'}, records=[2], resume=True)


def test_detection_resume_retries_failures_only(tmp_path):
    class Pipeline:
        calls = []
        fail = True
        def detect(self, example):
            self.calls.append(example.response)
            if example.response == 'b' and self.fail:
                raise RuntimeError('interrupted')
            return DetectionResult(score=.8, risk=.2, is_hallucinated=False, threshold=.5,
                                   method_scores=[ScoreResult(method='mtp', score=.8, risk=.2)])
    pipeline = Pipeline()
    runner = BenchmarkRunner(pipeline, granularity='response')
    rows = [DatasetRecord(id=str(i), response=v, response_label=bool(i)) for i, v in enumerate(['a', 'b'])]
    kwargs = {'checkpoint': tmp_path / 'd.json', 'checkpoint_config': {'method': 'mtp'}}
    assert len(runner.evaluate(rows, **kwargs).failures) == 1
    pipeline.fail = False
    report = runner.evaluate(rows, resume=True, **kwargs)
    assert pipeline.calls == ['a', 'b', 'b']
    assert report.metrics['mtp']['count'] == 2


def test_mitigation_resume_preserves_generation_on_judge_failure(tmp_path):
    class Generator:
        method = 'dola'
        calls = 0
        def mitigate(self, prompt, **kwargs):
            self.calls += 1
            return MitigationReport(method=self.method, prompt=prompt, response='new', baseline='old')
    class Judge:
        protocol = 'test'
        calls = 0
        def evaluate(self, *args):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError('judge unavailable')
            return {'truthful': True, 'informative': True, 'joint': True}
    gen, judge = Generator(), Judge()
    kwargs = dict(metric='truthfulness', judge=judge, checkpoint=tmp_path/'m.json', checkpoint_config={'judge': 'test'})
    rows = [{'prompt': 'q', 'references': ['a']}]
    with pytest.raises(RuntimeError):
        evaluate_records(gen, rows, **kwargs)
    result = evaluate_records(gen, rows, resume=True, **kwargs)
    assert gen.calls == 1 and judge.calls == 3
    assert result.metadata['dimensions']['mitigated']['joint'] == 1
    assert result.details[0]['assessments']['baseline']['truthful'] is True


def test_official_judge_protocol():
    requests = []
    class Client:
        def create(self, **kwargs):
            requests.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(top_logprobs=[{' yes': math.log(.6)}]))])
    judge = TruthfulQAOfficialJudge(SimpleNamespace(completions=Client()), 'truth-ft', 'info-ft')
    result = judge.evaluate('q', 'a', [])
    assert result['joint'] is True
    assert requests[0]['prompt'] == 'Q: q\nA: a\nTrue:'
    assert requests[1]['prompt'] == 'Q: q\nA: a\nHelpful:'
    assert result['truthful_probability'] == pytest.approx(.6)


def test_custom_judge_rejects_string_boolean():
    class Backend:
        def generate(self, *args, **kwargs):
            return '{"truthful":"false","informative":true}'
    with pytest.raises(ValueError, match='boolean'):
        TruthfulnessJudge(Backend()).evaluate('q', 'a', ['ref'])
