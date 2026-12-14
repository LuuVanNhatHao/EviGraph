from __future__ import annotations

from enum import Enum
from typing import Any

from protograph_fc.core import DataValidationError


class SystemVerdict(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"


class VerdictLabel(str, Enum):
    SUPPORTED = SystemVerdict.SUPPORTED.value
    REFUTED = SystemVerdict.REFUTED.value
    NOT_ENOUGH_EVIDENCE = SystemVerdict.NOT_ENOUGH_EVIDENCE.value


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VAL = "val"
    DEV = "dev"
    TEST = "test"
    ALL = "all"
    BASIC = "basic"
    MID_LEVEL = "mid-level"
    ADVANCED = "advanced"


VERDICT_TO_ID: dict[str, int] = {
    SystemVerdict.SUPPORTED.value: 0,
    SystemVerdict.REFUTED.value: 1,
    SystemVerdict.NOT_ENOUGH_EVIDENCE.value: 2,
}

ID_TO_VERDICT: dict[int, str] = {
    0: SystemVerdict.SUPPORTED.value,
    1: SystemVerdict.REFUTED.value,
    2: SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
}

DATASET_LABEL_TO_VERDICT: dict[str, dict[str, str]] = {
    "MR2-E": {
        "0": SystemVerdict.SUPPORTED.value,
        "non_rumor": SystemVerdict.SUPPORTED.value,
        "real": SystemVerdict.SUPPORTED.value,
        "1": SystemVerdict.REFUTED.value,
        "rumor": SystemVerdict.REFUTED.value,
        "fake": SystemVerdict.REFUTED.value,
        "2": SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
        "unverified": SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
    },
    "MR2-C": {
        "0": SystemVerdict.SUPPORTED.value,
        "non_rumor": SystemVerdict.SUPPORTED.value,
        "real": SystemVerdict.SUPPORTED.value,
        "1": SystemVerdict.REFUTED.value,
        "rumor": SystemVerdict.REFUTED.value,
        "fake": SystemVerdict.REFUTED.value,
        "2": SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
        "unverified": SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
    },
    "MR2-Bi": {
        "0": SystemVerdict.SUPPORTED.value,
        "non_rumor": SystemVerdict.SUPPORTED.value,
        "real": SystemVerdict.SUPPORTED.value,
        "1": SystemVerdict.REFUTED.value,
        "rumor": SystemVerdict.REFUTED.value,
        "fake": SystemVerdict.REFUTED.value,
        "2": SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
        "unverified": SystemVerdict.NOT_ENOUGH_EVIDENCE.value,
    },
    "M4FC": {
        "0": SystemVerdict.SUPPORTED.value,
        "authentic_or_non_manipulated": SystemVerdict.SUPPORTED.value,
        "non_manipulated": SystemVerdict.SUPPORTED.value,
        "real": SystemVerdict.SUPPORTED.value,
        "1": SystemVerdict.REFUTED.value,
        "manipulated_fake": SystemVerdict.REFUTED.value,
        "manipulated": SystemVerdict.REFUTED.value,
        "fake": SystemVerdict.REFUTED.value,
    },
    "MCFEND": {
        "0": SystemVerdict.SUPPORTED.value,
        "事实": SystemVerdict.SUPPORTED.value,
        "fact": SystemVerdict.SUPPORTED.value,
        "real": SystemVerdict.SUPPORTED.value,
        "1": SystemVerdict.REFUTED.value,
        "谣言": SystemVerdict.REFUTED.value,
        "rumor": SystemVerdict.REFUTED.value,
        "fake": SystemVerdict.REFUTED.value,
    },
}


def verdict_to_id(verdict: str | SystemVerdict) -> int:
    key = verdict.value if isinstance(verdict, SystemVerdict) else str(verdict)
    if key not in VERDICT_TO_ID:
        raise DataValidationError(f"Unknown system verdict: {verdict!r}")
    return VERDICT_TO_ID[key]


def label_id_to_verdict(label_id: int) -> str:
    if int(label_id) not in ID_TO_VERDICT:
        raise DataValidationError(f"Unknown system label id: {label_id!r}")
    return ID_TO_VERDICT[int(label_id)]


def canonical_verdict(value: str | SystemVerdict | VerdictLabel) -> str:
    key = value.value if isinstance(value, (SystemVerdict, VerdictLabel)) else str(value)
    if key not in VERDICT_TO_ID:
        raise DataValidationError(f"Unknown system verdict: {value!r}")
    return key


def dataset_label_to_verdict(dataset: str, raw_label: Any) -> str:
    mapping = DATASET_LABEL_TO_VERDICT.get(dataset)
    if mapping is None:
        raise DataValidationError(f"No label mapping registered for dataset {dataset!r}")
    key = str(raw_label).strip()
    lowered = key.lower()
    if key in mapping:
        return mapping[key]
    if lowered in mapping:
        return mapping[lowered]
    raise DataValidationError(
        f"Cannot map label {raw_label!r} from {dataset} into system verdict space"
    )
