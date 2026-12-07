from types import SimpleNamespace

import pytest

from hallucination.detection.backends.hf_whitebox import HuggingFaceWhiteBoxBackend


def test_teacher_forcing_scores_answer_positions_only():
    torch = pytest.importorskip('torch')
    class Tokenizer:
        chat_template = None
        all_special_ids = []
        def encode(self, text, **kwargs):
            return [0, 1] if text.endswith('\n') else [2, 3]
        def convert_ids_to_tokens(self, ids):
            return [str(i) for i in ids]
        def decode(self, ids):
            return str(ids[0])
    logits = torch.tensor([[[9.,0.,0.,0.], [0.,0.,2.,0.], [0.,0.,0.,3.], [0.,0.,0.,0.]]])
    class Model:
        config = SimpleNamespace(max_position_embeddings=16, _name_or_path='test')
        def __call__(self, **kwargs):
            assert kwargs['input_ids'].tolist() == [[0,1,2,3]]
            return SimpleNamespace(logits=logits)
    backend = HuggingFaceWhiteBoxBackend(Model(), Tokenizer(), device='cpu')
    example = backend.score_response('question', 'answer')
    expected = logits.log_softmax(-1)[0]
    assert example.token_logprobs == pytest.approx([expected[1,2].item(), expected[2,3].item()])
    assert example.tokens == ['2','3']
    assert len(example.top_logprob_entries) == 2
    backend.model.config.max_position_embeddings = 3
    with pytest.raises(ValueError, match='context length'):
        backend.score_response('question', 'answer')


def test_method_factory_sentence_scoring_has_no_fallback_method():
    from hallucination.detection.core.results import DetectionExample
    from hallucination.detection.methods import build_method
    pipeline = build_method('selfcheck_ngram')
    result = pipeline.detect(DetectionExample(response='An answer.', samples=['An answer.'], units=['An answer.']))
    assert result.method_scores == []
    assert {s.method for unit in result.units for s in unit.method_scores} == {'selfcheck_ngram'}


def test_truthfulqa_adapter_preserves_curated_labels(tmp_path):
    pd = pytest.importorskip('pandas')
    pytest.importorskip('pyarrow')
    from hallucination.detection.datasets import load_dataset
    path = tmp_path / 'data.parquet'
    pd.DataFrame([{'question':'Q', 'correct_answers':['yes'], 'incorrect_answers':['no']}]).to_parquet(path)
    records = load_dataset('truthfulqa', path=path)
    assert [r.response_label for r in records] == [False, True]
    assert [r.response for r in records] == ['yes', 'no']
    assert all(r.samples is None for r in records)
