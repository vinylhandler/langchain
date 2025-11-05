"""Test chain loading functionality."""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.prompts import PromptTemplate

from langchain.chains.api.base import APIChain
from langchain.chains.hyde.base import HypotheticalDocumentEmbedder
from langchain.chains.llm import LLMChain
from langchain.chains.loading import (
    _load_api_chain,
    _load_chain_from_file,
    _load_hyde_chain,
    _load_llm_chain,
    load_chain,
    load_chain_from_config,
)


@pytest.mark.requires("langchain_community")
class TestLoadLLMChain:
    """Test loading LLM chains from config."""

    def test_load_llm_chain_with_llm_config(self) -> None:
        """Test loading LLM chain with llm config."""
        config = {
            "llm": {"_type": "fake-list", "responses": ["test"]},
            "prompt": {"_type": "prompt", "template": "test {input}"},
        }

        with patch("langchain.chains.loading.load_llm_from_config") as mock_load:
            mock_llm = Mock()
            mock_load.return_value = mock_llm

            with patch(
                "langchain.chains.loading.load_prompt_from_config"
            ) as mock_prompt:
                mock_prompt_obj = PromptTemplate(
                    input_variables=["input"], template="test {input}"
                )
                mock_prompt.return_value = mock_prompt_obj

                chain = _load_llm_chain(config)

                assert isinstance(chain, LLMChain)
                mock_load.assert_called_once()
                mock_prompt.assert_called_once()

    def test_load_llm_chain_with_llm_path(self) -> None:
        """Test loading LLM chain with llm path."""
        config = {
            "llm_path": "path/to/llm.json",
            "prompt": {"_type": "prompt", "template": "test {input}"},
        }

        with patch("langchain.chains.loading.load_llm") as mock_load:
            mock_llm = Mock()
            mock_load.return_value = mock_llm

            with patch(
                "langchain.chains.loading.load_prompt_from_config"
            ) as mock_prompt:
                mock_prompt_obj = PromptTemplate(
                    input_variables=["input"], template="test {input}"
                )
                mock_prompt.return_value = mock_prompt_obj

                chain = _load_llm_chain(config)

                assert isinstance(chain, LLMChain)
                mock_load.assert_called_once_with("path/to/llm.json")

    def test_load_llm_chain_missing_llm(self) -> None:
        """Test error when neither llm nor llm_path provided."""
        config = {
            "prompt": {"_type": "prompt", "template": "test {input}"},
        }

        with pytest.raises(
            ValueError, match="One of `llm` or `llm_path` must be present"
        ):
            _load_llm_chain(config)

    def test_load_llm_chain_with_prompt_path(self) -> None:
        """Test loading LLM chain with prompt path."""
        config = {
            "llm": {"_type": "fake-list", "responses": ["test"]},
            "prompt_path": "path/to/prompt.json",
        }

        with patch("langchain.chains.loading.load_llm_from_config") as mock_load:
            mock_llm = Mock()
            mock_load.return_value = mock_llm

            with patch("langchain.chains.loading.load_prompt") as mock_prompt:
                mock_prompt_obj = PromptTemplate(
                    input_variables=["input"], template="test {input}"
                )
                mock_prompt.return_value = mock_prompt_obj

                chain = _load_llm_chain(config)

                assert isinstance(chain, LLMChain)
                mock_prompt.assert_called_once_with("path/to/prompt.json")

    def test_load_llm_chain_missing_prompt(self) -> None:
        """Test error when neither prompt nor prompt_path provided."""
        config = {
            "llm": {"_type": "fake-list", "responses": ["test"]},
        }

        with patch("langchain.chains.loading.load_llm_from_config") as mock_load:
            mock_llm = Mock()
            mock_load.return_value = mock_llm

            with pytest.raises(
                ValueError, match="One of `prompt` or `prompt_path` must be present"
            ):
                _load_llm_chain(config)


@pytest.mark.requires("langchain_community")
class TestLoadHydeChain:
    """Test loading Hyde chain from config."""

    def test_load_hyde_chain_with_llm_chain_config(self) -> None:
        """Test loading Hyde chain with llm_chain config."""
        config = {
            "llm_chain": {
                "_type": "llm_chain",
                "llm": {"_type": "fake-list", "responses": ["test"]},
                "prompt": {"_type": "prompt", "template": "test {input}"},
            }
        }
        mock_embeddings = Mock()

        with patch("langchain.chains.loading.load_chain_from_config") as mock_load:
            mock_chain = Mock(spec=LLMChain)
            mock_load.return_value = mock_chain

            chain = _load_hyde_chain(config, embeddings=mock_embeddings)

            assert isinstance(chain, HypotheticalDocumentEmbedder)
            mock_load.assert_called_once()

    def test_load_hyde_chain_missing_embeddings(self) -> None:
        """Test error when embeddings not provided."""
        config = {
            "llm_chain": {
                "_type": "llm_chain",
                "llm": {"_type": "fake-list", "responses": ["test"]},
                "prompt": {"_type": "prompt", "template": "test {input}"},
            }
        }

        with patch("langchain.chains.loading.load_chain_from_config") as mock_load:
            mock_chain = Mock(spec=LLMChain)
            mock_load.return_value = mock_chain

            with pytest.raises(ValueError, match="embeddings"):
                _load_hyde_chain(config)


@pytest.mark.requires("langchain_community")
class TestLoadAPIChain:
    """Test loading API chain from config."""

    def test_load_api_chain(self) -> None:
        """Test loading API chain."""
        config = {
            "llm_chain": {
                "_type": "llm_chain",
                "llm": {"_type": "fake-list", "responses": ["test"]},
                "prompt": {"_type": "prompt", "template": "test {input}"},
            },
            "api_docs": "Test API docs",
        }

        with patch("langchain.chains.loading.load_chain_from_config") as mock_load:
            mock_chain = Mock(spec=LLMChain)
            mock_load.return_value = mock_chain

            with patch("langchain.chains.loading.TextRequestsWrapper") as mock_wrapper:
                mock_requests = Mock()
                mock_wrapper.return_value = mock_requests

                chain = _load_api_chain(config)

                assert isinstance(chain, APIChain)


@pytest.mark.requires("langchain_community")
class TestLoadChainFromConfig:
    """Test load_chain_from_config function."""

    def test_load_chain_from_config_llm_chain(self) -> None:
        """Test loading llm_chain type."""
        config = {
            "_type": "llm_chain",
            "llm": {"_type": "fake-list", "responses": ["test"]},
            "prompt": {"_type": "prompt", "template": "test {input}"},
        }

        with patch("langchain.chains.loading._load_llm_chain") as mock_load:
            mock_chain = Mock(spec=LLMChain)
            mock_load.return_value = mock_chain

            chain = load_chain_from_config(config)

            assert chain == mock_chain
            mock_load.assert_called_once()

    def test_load_chain_from_config_missing_type(self) -> None:
        """Test error when _type not in config."""
        config = {
            "llm": {"_type": "fake-list", "responses": ["test"]},
        }

        with pytest.raises(ValueError, match="Must specify a chain Type in config"):
            load_chain_from_config(config)

    def test_load_chain_from_config_unsupported_type(self) -> None:
        """Test error for unsupported chain type."""
        config = {
            "_type": "unsupported_chain_type",
        }

        with pytest.raises(
            ValueError, match="Loading unsupported_chain_type chain not supported"
        ):
            load_chain_from_config(config)


@pytest.mark.requires("langchain_community")
class TestLoadChain:
    """Test load_chain function."""

    def test_load_chain_from_json_file(self) -> None:
        """Test loading chain from JSON file."""
        config = {
            "_type": "llm_chain",
            "llm": {"_type": "fake-list", "responses": ["test"]},
            "prompt": {"_type": "prompt", "template": "test {input}"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            temp_path = f.name

        try:
            with patch("langchain.chains.loading._load_llm_chain") as mock_load:
                mock_chain = Mock(spec=LLMChain)
                mock_load.return_value = mock_chain

                chain = load_chain(temp_path)

                assert chain == mock_chain
        finally:
            Path(temp_path).unlink()

    def test_load_chain_from_yaml_file(self) -> None:
        """Test loading chain from YAML file."""
        config_str = """
_type: llm_chain
llm:
  _type: fake-list
  responses:
    - test
prompt:
  _type: prompt
  template: "test {input}"
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(config_str)
            temp_path = f.name

        try:
            with patch("langchain.chains.loading._load_llm_chain") as mock_load:
                mock_chain = Mock(spec=LLMChain)
                mock_load.return_value = mock_chain

                chain = load_chain(temp_path)

                assert chain == mock_chain
        finally:
            Path(temp_path).unlink()

    def test_load_chain_unsupported_file_type(self) -> None:
        """Test error for unsupported file type."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="File type must be json or yaml"):
                load_chain(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_load_chain_from_lc_url_raises(self) -> None:
        """Test that loading from lc:// raises RuntimeError."""
        with pytest.raises(RuntimeError, match="deprecated github-based Hub"):
            load_chain("lc://chains/test-chain.json")


@pytest.mark.requires("langchain_community")
class TestLoadChainFromFile:
    """Test _load_chain_from_file function."""

    def test_load_from_json_with_path_object(self) -> None:
        """Test loading from Path object with JSON."""
        config = {
            "_type": "llm_chain",
            "llm": {"_type": "fake-list", "responses": ["test"]},
            "prompt": {"_type": "prompt", "template": "test {input}"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            temp_path = Path(f.name)

        try:
            with patch("langchain.chains.loading._load_llm_chain") as mock_load:
                mock_chain = Mock(spec=LLMChain)
                mock_load.return_value = mock_chain

                chain = _load_chain_from_file(temp_path)

                assert chain == mock_chain
        finally:
            temp_path.unlink()

    def test_load_from_yaml_with_string_path(self) -> None:
        """Test loading from string path with YAML."""
        config_str = """
_type: llm_chain
llm:
  _type: fake-list
  responses:
    - test
prompt:
  _type: prompt
  template: "test {input}"
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(config_str)
            temp_path = f.name

        try:
            with patch("langchain.chains.loading._load_llm_chain") as mock_load:
                mock_chain = Mock(spec=LLMChain)
                mock_load.return_value = mock_chain

                chain = _load_chain_from_file(temp_path)

                assert chain == mock_chain
        finally:
            Path(temp_path).unlink()
