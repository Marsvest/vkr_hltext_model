import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    DebertaV2ForQuestionAnswering,
    PreTrainedTokenizer,
    BatchEncoding,
)
from transformers.modeling_outputs import QuestionAnsweringModelOutput
from torch.nn.functional import softmax
from torch import Tensor

from hltext_model.types import ModelAnswer


current_directory = str(Path(__file__).parent.absolute())
global_model_path: str = current_directory + "/legacy_model"


class BaseModel:
    wf_question: str = "Какой график работы?"
    ts_question: str = "Какая используется техника, автомобиль?"

    def __init__(self, model_path: str) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model: DebertaV2ForQuestionAnswering = (
            AutoModelForQuestionAnswering.from_pretrained(model_path)
        )
        self.model.to(self.device)

    def _fast_predict(self, question: str, context: str) -> str:
        inputs = self.tokenizer(question, context, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        answer_start_index: int = torch.argmax(outputs.start_logits).item()
        answer_end_index: int = torch.argmax(outputs.end_logits).item() + 1

        text_answer: str = self.tokenizer.convert_tokens_to_string(
            self.tokenizer.convert_ids_to_tokens(
                inputs["input_ids"][0][answer_start_index:answer_end_index]
            )
        )

        return text_answer

    def _predict(
        self, question: str, context: str, answer_type: ModelAnswer.Type
    ) -> ModelAnswer:
        inputs: BatchEncoding = self.tokenizer(
            question, context, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs: QuestionAnsweringModelOutput = self.model(**inputs)

        start_probs: Tensor = softmax(outputs.start_logits[0], dim=0)
        end_probs: Tensor = softmax(outputs.end_logits[0], dim=0)

        answer_start_index: int = torch.argmax(outputs.start_logits).item()
        answer_end_index: int = torch.argmax(outputs.end_logits).item() + 1

        start_confidence = start_probs[answer_start_index].item()
        end_confidence = end_probs[answer_end_index - 1].item()
        mean_confidence: float = (start_confidence + end_confidence) / 2

        text_answer: str = self.tokenizer.convert_tokens_to_string(
            self.tokenizer.convert_ids_to_tokens(
                inputs["input_ids"][0][answer_start_index:answer_end_index]
            )
        )

        answer: ModelAnswer = ModelAnswer(
            text_answer, mean_confidence, type=answer_type
        )
        return answer


class Model(BaseModel):
    def __init__(self) -> None:
        super().__init__(global_model_path)

    def predict_schedule(self, context: str) -> ModelAnswer:
        answer: ModelAnswer = self._predict(
            self.wf_question, context, ModelAnswer.Type.work_format
        )

        return answer

    def predict_transport(self, context: str) -> ModelAnswer:
        answer: ModelAnswer = self._predict(
            self.ts_question, context, ModelAnswer.Type.transport
        )

        return answer


class FastModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(global_model_path)

    def predict_schedule(self, context: str) -> str:
        answer: str = self._fast_predict(self.wf_question, context)

        return answer

    def predict_transport(self, context: str) -> str:
        answer: str = self._fast_predict(self.ts_question, context)

        return answer
