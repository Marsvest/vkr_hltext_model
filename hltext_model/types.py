from dataclasses import dataclass
from enum import Enum


@dataclass
class ModelAnswer:
    """Тип данных для ответа модели"""

    class Type(Enum):
        """Тип транспорта

        Args:
            Enum (_type_): Значения транспортов
        """

        transport = "ts"
        work_format = "wf"
        not_set = "none"

    text: str
    prediction: float
    type: Type
