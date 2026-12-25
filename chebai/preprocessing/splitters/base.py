"""Shared functionality for the splitter mixins."""

from __future__ import annotations

from abc import ABC

import pandas as pd

from chebai.preprocessing.datasets.base import _DynamicDataset


class _BaseSplitter(_DynamicDataset, ABC):
    """
    Base class for splitter mixins.

    Splits are always computed on the non-augmented processed data (`data.pkl`), not on the
    encoded data (`data.pt`): augmented copies of a molecule share its ID and must not end up
    in different splits. Splitters return only the IDs of each split, which
    `_generate_dynamic_splits` writes to `splits.csv`.
    """

    def _load_data_for_splitting(self) -> pd.DataFrame:
        """
        Loads the non-augmented processed data (`data.pkl`) as a DataFrame.

        Returns:
            pd.DataFrame: The processed data, with the ID at column index `self._ID_IDX`
            and the labels starting at column index `self._LABELS_START_IDX`.
        """
        # Use the fixed name instead of `processed_main_file_names_dict["data"]`, which points to
        # the augmented data if augmentation is enabled.
        df_raw = self.get_processed_pickled_df_file("data.pkl")
        if df_raw is None:
            raise ValueError(
                "Processed data file 'data.pkl' not found. Please run the prepare_data() method first."
            )
        return df_raw

    def _split_dfs_to_ids(
        self, splits: dict[str, pd.DataFrame]
    ) -> tuple[list, list, list]:
        """
        Extracts the IDs of the train, validation, and test splits.

        Args:
            splits (dict[str, pd.DataFrame]): Splits of `data.pkl`, keyed by `train`,
                `validation`, and `test`.

        Returns:
            tuple[list, list, list]: The IDs of the train, validation, and test splits.
        """
        assert self._ID_IDX is not None, (
            f"{type(self).__name__} must define `_ID_IDX` to generate splits"
        )
        return tuple(
            splits[name].iloc[:, self._ID_IDX].tolist()
            for name in ("train", "validation", "test")
        )
