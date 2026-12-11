import json
from unittest.mock import patch

import pytest

from experiment_tools.darekg_fpd import fpd_llm_path_scorer as scoring
from experiment_tools.darekg_fpd.fpd_low_api_verifier import (
    calibrate_margin_threshold, select_with_verifier,
)


@pytest.mark.parametrize('value', [True, False, None, '0.5', -0.1, 1.1, float('nan'), float('inf')])
def test_rejects_invalid_scalar(value):
    assert scoring.valid_scalar_score(value) is None


def test_invalid_api_score_not_clipped():
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            return json.dumps({'choices': [{'message': {'content': '{"score": 8, "reason": "bad"}'}}]}).encode()
    with patch.object(scoring.urllib.request, 'urlopen', return_value=Response()):
        score, meta = scoring.call_score({'api_base': 'https://example.invalid', 'model_name': 'mock'}, 'mock', [])
    assert score is None and meta['ok'] is False


def test_missing_score_stays_missing(tmp_path):
    source, cache, out = [tmp_path / name for name in ('input.jsonl', 'cache.jsonl', 'output.jsonl')]
    source.write_text(json.dumps({'trajectory_id': 't', 'qid': 'q', 'successful': True, 'heuristic_alignment_score': 0.9}) + '\n')
    cache.write_text('')
    scoring.apply_scores_to_trajectories(source, cache, out)
    assert json.loads(out.read_text())['llm_semantic_score'] is None


def test_calibration_keeps_ties_and_accounts_for_singletons():
    dev = [[1, 1], [1, 1], [3, 1], [5]]
    assert calibrate_margin_threshold(dev, 0.25) == -1
    assert calibrate_margin_threshold(dev, 0.5) == 0
    assert calibrate_margin_threshold(dev, 1) == 2


def test_verifier_filters_fields_and_bounds_choice():
    candidates = [{'candidate_id': f'c{i}', 'gold_label': 1, 'teacher_score': 9} for i in range(3)]
    seen = []
    def verify(payload):
        seen.append(payload)
        return {'candidate_id': 'c2'}
    result = select_with_verifier('q', candidates, [1, .9, .8], threshold=.2, top_k=2, verifier=verify)
    assert result == {'candidate_id': 'c0', 'triggered': True, 'fallback': True}
    assert 'gold_label' not in json.dumps(seen) and 'teacher_score' not in json.dumps(seen)
    assert seen[0]['allowed_candidate_ids'] == ['c0', 'c1']


def test_standard_path_never_calls_verifier():
    def fail(_): raise AssertionError('No call expected')
    result = select_with_verifier('q', [{'candidate_id': 'c0'}, {'candidate_id': 'c1'}], [3, 1], threshold=.1, top_k=2, verifier=fail)
    assert result['candidate_id'] == 'c0' and not result['triggered']


def test_verifier_accepts_only_one_existing_id_and_failure_falls_back():
    candidates = [{'candidate_id': 'a'}, {'candidate_id': 'b'}]
    result = select_with_verifier('q', candidates, [1, 1], threshold=0, top_k=2, verifier=lambda _: '{"candidate_id":"b"}')
    assert result['candidate_id'] == 'b' and not result['fallback']
    def error(_): raise TimeoutError()
    result = select_with_verifier('q', candidates, [1, 1], threshold=0, top_k=2, verifier=error)
    assert result['candidate_id'] == 'a' and result['fallback']


def test_empty_teacher_cache_leaves_answer_supervision_available(tmp_path):
    from experiment_tools.fpdkg_v2.metaqa_dataset_builder import load_llm_scores
    cache = tmp_path / "empty.jsonl"
    cache.write_text("")
    assert load_llm_scores(cache) == {}
