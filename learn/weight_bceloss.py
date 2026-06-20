from torch import Tensor
from torch.nn import BCELoss


class WeightBCELoss(BCELoss):
    def __init__(
        self,
        weight: Tensor | None = None,
        size_average=None,
        reduce=None,
    ) -> None:
        super().__init__(
            weight=weight, size_average=size_average, reduce=reduce, reduction="mean"
        )

    def forward(
        self, input: Tensor, target: Tensor, weight: Tensor | None = None
    ) -> Tensor:
        output: Tensor = super().forward(input, target)
        weighted_output: Tensor = output * weight.mean()

        return weighted_output
