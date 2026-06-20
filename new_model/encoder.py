from typing import Optional


class Encoder:
    _mapping: dict[tuple[int, int], int]
    _inverse_mapping: list[tuple[int, int]]
    _count_classes: int

    def __init__(self, answers: list[list[tuple[int, int]]]) -> None:
        flattened_answers: list[tuple[int, int]] = [
            item for sublist in answers for item in sublist
        ]

        unique_answers = list(set(flattened_answers))

        self._mapping: dict[tuple[int, int], int] = {
            ans: idx for idx, ans in enumerate(unique_answers)
        }
        self._inverse_mapping: list[tuple[int, int]] = unique_answers
        self._count_classes = len(self._inverse_mapping)

    def encode(self, answers: list[tuple[int, int]]) -> list[int]:
        results: list[int] = [0] * self._count_classes
        for answer in answers:
            position: Optional[int] = self._mapping.get(answer, None)
            if position:
                results[position] = 1

        return results

    def decode(
        self, targets_classes: list[int], threshold: float = 0.5
    ) -> list[tuple[int, int]]:
        results: list[tuple[int, int]] = []
        for num, target_value in enumerate(targets_classes):
            if target_value > threshold:
                result: tuple[int, int] = self._inverse_mapping[num]
                results.append(result)

        return results

    @property
    def classes(self) -> list[int]:
        """Возвращает список доступных ID классов."""
        return list(range(len(self._inverse_mapping)))

    @property
    def class_count(self) -> int:
        """Количество уникальных классов."""
        return self._count_classes
