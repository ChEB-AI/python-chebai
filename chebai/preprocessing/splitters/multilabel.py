"""Generate stratified train/validation/test splits from ChEBI DataFrames."""

from __future__ import annotations

from abc import ABC

from chebai.preprocessing.splitters.base import _BaseSplitter


class MultiLabelSplitter(_BaseSplitter, ABC):
    def _get_data_splits(self) -> tuple[list, list, list]:
        """
        Generates stratified training, validation, and test splits of `data.pkl` and returns their IDs.
        """
        df_data = self._load_data_for_splitting()

        from chebi_utils import create_multilabel_splits

        splits = create_multilabel_splits(
            df_data,
            self._LABELS_START_IDX,
            1 - self.validation_split - self.test_split,
            self.validation_split,
            self.test_split,
            self.dynamic_data_split_seed,
        )
        return self._split_dfs_to_ids(splits)
