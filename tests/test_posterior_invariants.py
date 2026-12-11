from experiment_tools.fpdkg_v2.grailqa_dataset_builder import trajectory_distribution
from experiment_tools.fpdkg_v2.posterior import PosteriorVariant, build_trajectory_posteriors
from experiment_tools.fpdkg_v2.schema import Action, Trajectory, TrajectoryStep, VisibleState


def _trajectory(name: str, score: float) -> Trajectory:
    stop = Action.stop()
    state = VisibleState(
        qid="q1",
        depth=0,
        frontier_entity_ids=("topic",),
        path_actions=(),
        available_actions=(stop,),
    )
    return Trajectory(
        trajectory_id=name,
        qid="q1",
        question="question",
        steps=(TrajectoryStep(state=state, selected_action_id=stop.action_id),),
        terminal_answer_ids=(name,),
        successful=True,
        llm_score=score,
        heuristic_score=score,
    )


def test_generic_gibbs_posterior_is_normalized() -> None:
    posterior = build_trajectory_posteriors(
        [_trajectory("a", 0.8), _trajectory("b", 0.2)],
        PosteriorVariant.LLM_SOFT,
        temperature=0.5,
    )["q1"]
    assert abs(sum(posterior.values()) - 1.0) < 1e-12
    assert posterior["a"] > posterior["b"]


def test_equal_score_relation_classes_ignore_row_multiplicity() -> None:
    rows = [
        {
            "qid": "q",
            "trajectory_id": f"class-a-{index}",
            "candidate_code": f"candidate-a-{index}",
            "relations": ["class_a"],
            "llm_alignment_score": 0.5,
        }
        for index in range(10)
    ]
    rows.append(
        {
            "qid": "q",
            "trajectory_id": "class-b-0",
            "candidate_code": "candidate-b-0",
            "relations": ["class_b"],
            "llm_alignment_score": 0.5,
        }
    )
    probabilities = trajectory_distribution(rows, "llm_soft_posterior", 1.0)
    assert abs(sum(probabilities[:10]) - 0.5) < 1e-12
    assert abs(probabilities[10] - 0.5) < 1e-12
    assert all(abs(probability - 0.05) < 1e-12 for probability in probabilities[:10])
    assert abs(sum(probabilities) - 1.0) < 1e-12
