from datetime import timedelta
import re
from typing import Optional

Interval = tuple[int, int]


def get_data() -> tuple[list[str], list[str]]:
    raw: list[str] = []
    generated: list[str] = []
    try:
        with open(file="dataset3.csv", mode="r", encoding="utf-8") as f:
            content: str = f.read()
            lines: list[str] = content.split(sep="|||end|||")

            for line in lines:
                line: str = line.strip()
                if not line:
                    continue

                data: list[str] = line.split(sep="|||sep|||")
                if len(data) == 2:
                    raw.append(data[0])
                    generated.append(data[1])

    except FileNotFoundError:
        raise Exception("Файл dataset3.csv не найден.")

    return raw, generated


def interval_filter(text: str) -> list[tuple[int, int]]:
    pattern = r"(\d{1,2})\s*(?:(недел.*|мес.*?|дн.*?)|)\s*(?:[\/|\\xх*-+]|\s(?:на|через|работы?|отдыха?|,|)\s)*(\d{1,2})"
    all_answers = []
    if text:
        answers: list[tuple[str, str, str]] = re.findall(pattern, text.lower())
        for answ in answers:
            if len(answ) == 3:
                start, mode, end = answ
                td = (timedelta(days=0), timedelta(days=0))

                if mode.startswith("недел"):
                    td = (
                        timedelta(weeks=float(start)),
                        timedelta(weeks=float(end)),
                    )
                elif mode.startswith("мес"):
                    td = (
                        timedelta(days=float(start) * 30),
                        timedelta(days=float(end) * 30),
                    )
                else:
                    td: tuple[timedelta, timedelta] = (
                        timedelta(days=float(start)),
                        timedelta(days=float(end)),
                    )

                if not (
                    (timedelta(days=10).days <= td[0].days <= timedelta(days=180).days)
                    and (
                        timedelta(days=10).days
                        <= td[1].days
                        <= timedelta(days=180).days
                    )
                ):
                    continue

                all_answers.append((td[0].days, td[1].days))

    return list(set(all_answers)) if len(list(set(all_answers))) > 0 else None


def make_list_data() -> tuple[list[str], list[str], list[tuple[int, ...]]]:
    raw_data, generated_data = get_data()
    seen_pairs: set[tuple[str, tuple[int, ...]]] = set()

    raw_input_list: list[str] = []
    input_list: list[str] = []
    target_list: list[tuple[int, ...]] = []

    for raw_item, item in zip(raw_data, generated_data):
        target_raw: Optional[list[int]] = interval_filter(item)

        if target_raw is None:
            continue

        if (
            isinstance(target_raw, list)
            and len(target_raw) > 0
            and isinstance(target_raw[0], (list, tuple))
        ):
            target_clean: tuple = tuple(
                tuple(x) if isinstance(x, (list, tuple)) else x for x in target_raw
            )
        else:
            target_clean: tuple = tuple(target_raw)

        pair = (item, target_clean)

        if pair in seen_pairs:
            continue

        raw_input_list.append(raw_item)
        input_list.append(item)
        target_list.append(target_clean)

        seen_pairs.add(pair)

    return raw_input_list, input_list, target_list
