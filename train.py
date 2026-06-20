import torch
import mlflow
from datetime import datetime
from torch.utils.data import DataLoader
from torch.nn import BCELoss
from torch import Tensor
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import numpy as np
from tqdm import tqdm
from typing import Literal

from learn.dataset import make_list_data
from learn.torch_dataset import TorchDataset
from learn.weight_bceloss import WeightBCELoss
from new_model.encoder import Encoder
from new_model.model import WorkFormatModel
from new_model.tokenizer import Tokenizer


class LearnInfrenece:
    def __init__(self) -> None:
        self.device: torch.device = (
            torch.device(device="cuda")
            if torch.cuda.is_available()
            else torch.device(device="cpu")
        )

        raw_input, input, target = make_list_data()

        (
            self.input_raw_train,
            self.input_raw_test,
            self.input_train,
            self.input_test,
            self.target_train,
            self.target_test,
        ) = train_test_split(raw_input, input, target, test_size=0.2, random_state=42)

        # self.encoder = Encoder(answers=self.target_train)
        self.encoder = Encoder(answers=target)

        tokenizer: Tokenizer = Tokenizer.from_pretrained(
            pretrained_model_name_or_path="microsoft/deberta-v3-large"
        )
        self.train_dataset = TorchDataset(
            raw_input=self.input_raw_train,
            input=self.input_train,
            target=self.target_train,
            encoder=self.encoder,
            tokenizer=tokenizer,
            device=self.device,
        )
        self.test_dataset = TorchDataset(
            raw_input=self.input_raw_test,
            input=self.input_test,
            target=self.target_test,
            encoder=self.encoder,
            tokenizer=tokenizer,
            device=self.device,
        )

        print(f"Train samples: {len(self.input_train)}")
        print(f"Test samples: {len(self.input_test)}")

    def _get_train_data(self, batch_size: int) -> DataLoader:
        dataloader = DataLoader(
            dataset=self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        return dataloader

    def _get_test_data(self, batch_size: int) -> DataLoader:
        dataloader = DataLoader(
            dataset=self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )
        return dataloader

    def train(
        self,
        model_dropout_rate: float,
        model_hidden_size: float,
        model_freeze_base_model: bool,
        model_pooling_type: Literal["mean", "cls"],
        train_batch_size: int,
        train_lr: float,
        train_epochs: int,
        validate_threshold: float,
    ) -> float:
        """
        Обучает модель и возвращает лучшую метрику val_f1_macro.
        """
        run_name = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        best_val_loss = 0.0

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                params={
                    "model.dropout_rate": model_dropout_rate,
                    "model.hidden_size": model_hidden_size,
                    "model.freeze_base_model": model_freeze_base_model,
                    "model.pooling_type": model_pooling_type,
                }
            )
            mlflow.log_params(
                params={
                    "train.batch_size": train_batch_size,
                    "train.learning_rate": train_lr,
                    "train.epochs": train_epochs,
                }
            )
            mlflow.log_params(
                params={
                    "validate_threshold": validate_threshold,
                }
            )
            model = WorkFormatModel(
                hidden_size=model_hidden_size,
                dropout_rate=model_dropout_rate,
                freeze_base_model=model_freeze_base_model,
                pooling_type=model_pooling_type,
                output_size=self.encoder.class_count,
            )
            model.to(self.device)

            criterion = WeightBCELoss()
            optimizer = AdamW(params=model.parameters(), lr=train_lr)

            train_dataloader: DataLoader = self._get_train_data(
                batch_size=train_batch_size
            )
            test_dataloader: DataLoader = self._get_test_data(
                batch_size=train_batch_size
            )

            model.train()

            for epoch in range(0, train_epochs):
                total_loss = 0.0
                for raw_input_batch, _, target, weight in tqdm(
                    train_dataloader, desc="Train"
                ):
                    optimizer.zero_grad()

                    output: Tensor = model(raw_input_batch)

                    loss: Tensor = criterion(output, target, weight=weight)
                    loss.backward()

                    optimizer.step()
                    total_loss += loss.item()

                mlflow.log_metric(key="train_loss", value=total_loss, step=epoch)
                print(f"Epoch {epoch + 1}: {total_loss}")

                val_metrics = self._validate(
                    model=model,
                    dataloader=test_dataloader,
                    epoch=epoch,
                    criterion=criterion,
                    train_batch_size=train_batch_size,
                    validate_threshold=validate_threshold,
                )

                # Сохраняем лучшую метрику
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]

        return best_val_loss

    def _validate(
        self,
        model: WorkFormatModel,
        dataloader: DataLoader,
        epoch: int,
        criterion: BCELoss,
        train_batch_size: int,
        validate_threshold: float,
    ) -> dict:
        model.eval()
        all_targets = []
        all_outputs = []
        total_val_loss = 0.0

        with torch.no_grad():
            for raw_input_batch, _, target, _ in tqdm(dataloader, desc="Test"):
                raw_input_batch: dict[str, Tensor] = {
                    k: v.to(dtype=torch.long, device=self.device)
                    for k, v in raw_input_batch.items()
                }
                output: Tensor = model(raw_input_batch)

                target: Tensor = target.to(dtype=torch.float32, device=self.device)

                loss: Tensor = criterion(
                    output, target, weight=torch.ones(train_batch_size)
                )
                total_val_loss += loss.item()

                all_outputs.append(output.cpu().numpy())
                all_targets.append(target.cpu().numpy())

        all_outputs = np.concatenate(all_outputs, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        all_preds = (all_outputs > validate_threshold).astype(int)

        accuracy = accuracy_score(all_targets, all_preds)

        precision = precision_score(
            all_targets, all_preds, average="macro", zero_division=0
        )
        recall = recall_score(all_targets, all_preds, average="macro", zero_division=0)
        f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

        val_loss = total_val_loss / len(dataloader)

        mlflow.log_metric(key="val_loss", value=val_loss, step=epoch)
        mlflow.log_metric(key="val_accuracy", value=accuracy, step=epoch)
        mlflow.log_metric(key="val_precision_macro", value=precision, step=epoch)
        mlflow.log_metric(key="val_recall_macro", value=recall, step=epoch)
        mlflow.log_metric(key="val_f1_macro", value=f1, step=epoch)

        return {
            "val_loss": val_loss,
            "val_accuracy": accuracy,
            "val_precision_macro": precision,
            "val_recall_macro": recall,
            "val_f1_macro": f1,
        }


if __name__ == "__main__":
    mlflow.set_experiment("FirstModel")

    learn_inf = LearnInfrenece()

    learn_inf.train(
        model_hidden_size=512,
        model_dropout_rate=0.5,
        model_freeze_base_model=True,
        model_pooling_type="cls",
        train_batch_size=2,
        train_lr=0.01,
        train_epochs=30,
        validate_threshold=0.5,
    )
