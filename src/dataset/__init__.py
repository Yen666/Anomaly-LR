from .dpo_dataset import make_dpo_data_module
from .grpo_dataset import make_grpo_data_module
from .sft_dataset import make_supervised_data_module
from .sft_dataset_pred import make_supervised_data_module_pred
from .lvr_sft_dataset import make_supervised_data_module_lvr
from .lvr_sft_dataset_packed import make_packed_supervised_data_module_lvr

try:
    from .lvr_sft_dataset_packed_fixedToken import make_packed_supervised_data_module_lvr_fixedToken
except ModuleNotFoundError:
    def make_packed_supervised_data_module_lvr_fixedToken(*args, **kwargs):
        raise ModuleNotFoundError(
            "src.dataset.lvr_sft_dataset_packed_fixedToken is missing in this repo checkout. "
            "This function is only required when max_lvr_tokens is used."
        )

__all__ =[
    "make_dpo_data_module",
    "make_supervised_data_module",
    "make_supervised_data_module_pred",
    "make_grpo_data_module",
    "make_supervised_data_module_lvr",
    "make_packed_supervised_data_module_lvr",
    "make_packed_supervised_data_module_lvr_fixedToken"
]
