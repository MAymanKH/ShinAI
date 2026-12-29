import asyncio

import pytest

from shin_ai.utils.similarity import (
    cosine_similarities,
    select_mmr_indices,
    select_mmr_indices_async,
    within_distance,
)


class TestDistanceConversion:
    def test_gate_is_inclusive_at_the_boundary(self) -> None:
        assert within_distance(0.84, 0.16)
        assert not within_distance(0.839, 0.16)

    def test_scores_increase_with_similarity(self) -> None:
        assert within_distance(1.0, 0.16)
        assert not within_distance(-1.0, 0.16)
        assert within_distance(-1.0, 2.0)


class TestMMR:
    def test_picks_the_most_relevant_first(self) -> None:
        query = [1.0, 0.0]
        candidates = [[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]]
        assert select_mmr_indices(query, candidates, 1) == [1]

    def test_prefers_a_diverse_second_pick_over_a_near_duplicate(self) -> None:
        query = [1.0, 0.0, 0.0]
        # 0 is the best match; 1 is a near-duplicate of it and only marginally
        # less relevant; 2 is slightly less relevant but distinct.
        candidates = [[0.8, 0.6, 0.0], [0.79, 0.61, 0.0], [0.75, 0.0, 0.66]]
        assert select_mmr_indices(query, candidates, 2) == [0, 2]

    def test_pure_relevance_when_lambda_is_one(self) -> None:
        query = [1.0, 0.0, 0.0]
        candidates = [[0.8, 0.6, 0.0], [0.79, 0.61, 0.0], [0.75, 0.0, 0.66]]
        assert select_mmr_indices(query, candidates, 2, lambda_param=1.0) == [0, 1]

    def test_returns_every_candidate_when_limit_exceeds_pool(self) -> None:
        query = [1.0, 0.0]
        candidates = [[1.0, 0.0], [0.0, 1.0]]
        assert sorted(select_mmr_indices(query, candidates, 99)) == [0, 1]

    def test_never_repeats_an_index(self) -> None:
        query = [1.0, 0.0, 0.0]
        candidates = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0]]
        selected = select_mmr_indices(query, candidates, 4)
        assert len(selected) == len(set(selected)) == 4

    @pytest.mark.parametrize("candidates", [[], [[]]])
    def test_empty_candidates_return_empty(self, candidates) -> None:
        assert select_mmr_indices([1.0, 0.0], candidates, 5) == []

    def test_non_positive_limit_returns_empty(self) -> None:
        assert select_mmr_indices([1.0, 0.0], [[1.0, 0.0]], 0) == []

    def test_handles_unnormalised_input(self) -> None:
        query = [3.0, 0.0]
        candidates = [[0.0, 7.0], [9.0, 0.0]]
        assert select_mmr_indices(query, candidates, 1) == [1]

    def test_async_wrapper_matches_sync_result(self) -> None:
        query = [1.0, 0.0, 0.0]
        candidates = [[0.8, 0.6, 0.0], [0.79, 0.61, 0.0], [0.75, 0.0, 0.66]]
        expected = select_mmr_indices(query, candidates, 2)
        assert asyncio.run(select_mmr_indices_async(query, candidates, 2)) == expected


class TestCosineSimilarities:
    def test_matches_hand_computed_values(self) -> None:
        similarities = cosine_similarities([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        assert list(similarities) == pytest.approx([1.0, 0.0, -1.0])

    def test_normalises_unnormalised_rows(self) -> None:
        similarities = cosine_similarities([5.0, 0.0], [[3.0, 0.0], [0.0, 9.0]])
        assert list(similarities) == pytest.approx([1.0, 0.0])

    def test_empty_matrix_returns_empty(self) -> None:
        assert len(cosine_similarities([1.0, 0.0], [])) == 0
