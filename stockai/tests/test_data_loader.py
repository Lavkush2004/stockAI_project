"""Tests for data loader."""

import pytest
import pandas as pd
import tempfile
import os

from stockai.data.loader import DataLoader, load_data


class TestDataLoader:
    """Tests for DataLoader class."""

    def test_load_csv(self, sample_data):
        """Test loading CSV file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_path = f.name

        try:
            loader = DataLoader()
            df = loader.load(temp_path)

            assert isinstance(df, pd.DataFrame)
            assert len(df) == len(sample_data)
            assert "Date" in df.columns
            assert pd.api.types.is_datetime64_any_dtype(df["Date"])
            assert df["Date"].is_monotonic_increasing
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent_file(self):
        """Test loading nonexistent file raises error."""
        loader = DataLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("/nonexistent/path.csv")

    def test_get_data_caches(self, sample_data):
        """Test get_data caches loaded data."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_path = f.name

        try:
            loader = DataLoader()
            df1 = loader.load(temp_path)
            df2 = loader.get_data()

            assert df1 is df2  # Same object (cached)
        finally:
            os.unlink(temp_path)

    def test_load_data_convenience(self, sample_data):
        """Test load_data convenience function."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_path = f.name

        try:
            df = load_data(temp_path)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == len(sample_data)
        finally:
            os.unlink(temp_path)


class TestDataLoaderEdgeCases:
    """Edge case tests for DataLoader."""

    def test_empty_dataframe(self):
        """Test handling of empty CSV."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Date,Close_df\n")
            temp_path = f.name

        try:
            loader = DataLoader()
            df = loader.load(temp_path)
            assert len(df) == 0
        finally:
            os.unlink(temp_path)

    def test_missing_date_column(self):
        """Test handling when date column missing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Close_df,Volume_df\n3000,100000\n")
            temp_path = f.name

        try:
            loader = DataLoader()
            df = loader.load(temp_path)
            # Should not crash, just warn
            assert "Date" not in df.columns
        finally:
            os.unlink(temp_path)