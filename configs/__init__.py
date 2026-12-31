"""Dataset settings shared by the demo and evaluation scripts."""

from .building_dataset_config import BUILDING_DATASET_CONFIGS
from .second_config import SECOND_DATASET_CONFIGS


def add_dataset_arguments(parser):
    # Accept the spellings used by the original command line as aliases.
    parser.add_argument(
        "--data_name", required=True,
        type=lambda name: "LEVIR-CD_256" if name == "LEVIR-CD" else name,
        choices=[*BUILDING_DATASET_CONFIGS, "SECOND"],
    )
    parser.add_argument(
        "--type_name", type=lambda name: name.lower().replace(" ", "_"),
        choices=list(SECOND_DATASET_CONFIGS), help="Required for SECOND",
    )


def get_config(data_name, type_name=None):
    if data_name == "SECOND":
        if type_name not in SECOND_DATASET_CONFIGS:
            raise ValueError("SECOND requires a valid --type_name")
        return SECOND_DATASET_CONFIGS[type_name]
    if data_name not in BUILDING_DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {data_name}")
    return BUILDING_DATASET_CONFIGS[data_name]
