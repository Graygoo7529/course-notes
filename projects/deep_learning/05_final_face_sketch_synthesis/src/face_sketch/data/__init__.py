"""数据工程模块：按人物身份防泄漏划分与配对同步几何增强。"""

from .splits import SplitManifest, SubjectPair, build_subject_splits, verify_no_leakage
from .transforms import align_face_by_eyes, prepare_paired_tensors

__all__ = [
    "SplitManifest",
    "SubjectPair",
    "align_face_by_eyes",
    "build_subject_splits",
    "prepare_paired_tensors",
    "verify_no_leakage",
]
