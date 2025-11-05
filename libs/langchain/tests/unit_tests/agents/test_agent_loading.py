"""Test agent loading functionality."""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.language_models import BaseLLM
from langchain_core.tools import Tool

from langchain.agents.loading import (
    _load_agent_from_file,
    _load_agent_from_tools,
    load_agent,
    load_agent_from_config,
)


@pytest.fixture
def mock_llm() -> BaseLLM:
    """Create a mock LLM."""
    return Mock(spec=BaseLLM)


@pytest.fixture
def mock_tools() -> list[Tool]:
    """Create mock tools."""
    tool = Mock(spec=Tool)
    tool.name = "test_tool"
    tool.description = "A test tool"
    return [tool]


class TestLoadAgentFromTools:
    """Test _load_agent_from_tools function."""

    def test_load_agent_from_tools_zero_shot(
        self, mock_llm: BaseLLM, mock_tools: list[Tool]
    ) -> None:
        """Test loading zero-shot agent from tools."""
        config = {"_type": "zero-shot-react-description"}

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_agent_class = Mock()
            mock_agent = Mock()
            mock_agent_class.from_llm_and_tools.return_value = mock_agent
            mock_classes.__getitem__.return_value = mock_agent_class
            mock_classes.__contains__.return_value = True

            agent = _load_agent_from_tools(config, mock_llm, mock_tools)

            assert agent == mock_agent
            mock_agent_class.from_llm_and_tools.assert_called_once_with(
                mock_llm, mock_tools
            )

    def test_load_agent_from_tools_unsupported_type(
        self, mock_llm: BaseLLM, mock_tools: list[Tool]
    ) -> None:
        """Test error for unsupported agent type."""
        config = {"_type": "unsupported-agent"}

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_classes.__contains__.return_value = False

            with pytest.raises(ValueError, match="not supported"):
                _load_agent_from_tools(config, mock_llm, mock_tools)

    def test_load_agent_from_tools_with_kwargs(
        self, mock_llm: BaseLLM, mock_tools: list[Tool]
    ) -> None:
        """Test loading agent with additional kwargs."""
        config = {"_type": "zero-shot-react-description"}

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_agent_class = Mock()
            mock_agent = Mock()
            mock_agent_class.from_llm_and_tools.return_value = mock_agent
            mock_classes.__getitem__.return_value = mock_agent_class
            mock_classes.__contains__.return_value = True

            agent = _load_agent_from_tools(
                config, mock_llm, mock_tools, max_iterations=5
            )

            assert agent == mock_agent
            mock_agent_class.from_llm_and_tools.assert_called_once_with(
                mock_llm, mock_tools, max_iterations=5
            )


class TestLoadAgentFromConfig:
    """Test load_agent_from_config function."""

    def test_load_agent_from_config_missing_type(self) -> None:
        """Test error when _type not in config."""
        config = {"llm_chain": {"_type": "llm_chain"}}

        with pytest.raises(ValueError, match="Must specify an agent Type"):
            load_agent_from_config(config)

    def test_load_agent_from_config_with_load_from_tools(
        self, mock_llm: BaseLLM, mock_tools: list[Tool]
    ) -> None:
        """Test loading agent with load_from_llm_and_tools."""
        config = {
            "_type": "zero-shot-react-description",
            "load_from_llm_and_tools": True,
        }

        with patch("langchain.agents.loading._load_agent_from_tools") as mock_load:
            mock_agent = Mock()
            mock_load.return_value = mock_agent

            agent = load_agent_from_config(config, llm=mock_llm, tools=mock_tools)

            assert agent == mock_agent
            mock_load.assert_called_once()

    def test_load_agent_from_config_missing_llm(self, mock_tools: list[Tool]) -> None:
        """Test error when llm not provided with load_from_llm_and_tools."""
        config = {
            "_type": "zero-shot-react-description",
            "load_from_llm_and_tools": True,
        }

        with pytest.raises(ValueError, match="LLM must be provided"):
            load_agent_from_config(config, tools=mock_tools)

    def test_load_agent_from_config_missing_tools(self, mock_llm: BaseLLM) -> None:
        """Test error when tools not provided with load_from_llm_and_tools."""
        config = {
            "_type": "zero-shot-react-description",
            "load_from_llm_and_tools": True,
        }

        with pytest.raises(ValueError, match="tools must be provided"):
            load_agent_from_config(config, llm=mock_llm)

    def test_load_agent_from_config_with_llm_chain(self) -> None:
        """Test loading agent with llm_chain in config."""
        config = {
            "_type": "zero-shot-react-description",
            "llm_chain": {"_type": "llm_chain"},
        }

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_agent_class = Mock()
            mock_agent = Mock()
            mock_agent_class.return_value = mock_agent
            mock_classes.__getitem__.return_value = mock_agent_class
            mock_classes.__contains__.return_value = True

            with patch("langchain.agents.loading.load_chain_from_config") as mock_load:
                mock_chain = Mock()
                mock_load.return_value = mock_chain

                agent = load_agent_from_config(config)

                assert agent == mock_agent
                mock_load.assert_called_once()

    def test_load_agent_from_config_with_llm_chain_path(self) -> None:
        """Test loading agent with llm_chain_path in config."""
        config = {
            "_type": "zero-shot-react-description",
            "llm_chain_path": "path/to/chain.json",
        }

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_agent_class = Mock()
            mock_agent = Mock()
            mock_agent_class.return_value = mock_agent
            mock_classes.__getitem__.return_value = mock_agent_class
            mock_classes.__contains__.return_value = True

            with patch("langchain.agents.loading.load_chain") as mock_load:
                mock_chain = Mock()
                mock_load.return_value = mock_chain

                agent = load_agent_from_config(config)

                assert agent == mock_agent
                mock_load.assert_called_once_with("path/to/chain.json")

    def test_load_agent_from_config_missing_llm_chain(self) -> None:
        """Test error when neither llm_chain nor llm_chain_path provided."""
        config = {
            "_type": "zero-shot-react-description",
        }

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_classes.__contains__.return_value = True

            with pytest.raises(ValueError, match="One of `llm_chain`"):
                load_agent_from_config(config)

    def test_load_agent_from_config_output_parser_warning(self) -> None:
        """Test that output_parser in config triggers warning."""
        config = {
            "_type": "zero-shot-react-description",
            "llm_chain": {"_type": "llm_chain"},
            "output_parser": {"_type": "some_parser"},
        }

        with patch("langchain.agents.loading.AGENT_TO_CLASS") as mock_classes:
            mock_agent_class = Mock()
            mock_agent = Mock()
            mock_agent_class.return_value = mock_agent
            mock_classes.__getitem__.return_value = mock_agent_class
            mock_classes.__contains__.return_value = True

            with (
                patch("langchain.agents.loading.load_chain_from_config"),
                patch("langchain.agents.loading.logger.warning") as mock_warning,
            ):
                load_agent_from_config(config)

                mock_warning.assert_called_once()
                assert "output parsers" in str(mock_warning.call_args)


class TestLoadAgent:
    """Test load_agent function."""

    def test_load_agent_from_json(self) -> None:
        """Test loading agent from JSON file."""
        config = {
            "_type": "zero-shot-react-description",
            "llm_chain": {"_type": "llm_chain"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            temp_path = f.name

        try:
            with patch("langchain.agents.loading.load_agent_from_config") as mock_load:
                mock_agent = Mock()
                mock_load.return_value = mock_agent

                agent = load_agent(temp_path)

                assert agent == mock_agent
        finally:
            Path(temp_path).unlink()

    def test_load_agent_from_yaml(self) -> None:
        """Test loading agent from YAML file."""
        config_str = """
_type: zero-shot-react-description
llm_chain:
  _type: llm_chain
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(config_str)
            temp_path = f.name

        try:
            with patch("langchain.agents.loading.load_agent_from_config") as mock_load:
                mock_agent = Mock()
                mock_load.return_value = mock_agent

                agent = load_agent(temp_path)

                assert agent == mock_agent
        finally:
            Path(temp_path).unlink()

    def test_load_agent_from_lc_url_raises(self) -> None:
        """Test that loading from lc:// raises RuntimeError."""
        with pytest.raises(RuntimeError, match="deprecated github-based Hub"):
            load_agent("lc://agents/test-agent.json")

    def test_load_agent_with_kwargs(self) -> None:
        """Test loading agent with additional kwargs."""
        config = {
            "_type": "zero-shot-react-description",
            "llm_chain": {"_type": "llm_chain"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            temp_path = f.name

        try:
            with patch("langchain.agents.loading.load_agent_from_config") as mock_load:
                mock_agent = Mock()
                mock_load.return_value = mock_agent

                agent = load_agent(temp_path, max_iterations=10)

                assert agent == mock_agent
                mock_load.assert_called_once()
                call_kwargs = mock_load.call_args[1]
                assert call_kwargs["max_iterations"] == 10
        finally:
            Path(temp_path).unlink()


class TestLoadAgentFromFile:
    """Test _load_agent_from_file function."""

    def test_load_from_json_with_path_object(self) -> None:
        """Test loading from Path object with JSON."""
        config = {
            "_type": "zero-shot-react-description",
            "llm_chain": {"_type": "llm_chain"},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            temp_path = Path(f.name)

        try:
            with patch("langchain.agents.loading.load_agent_from_config") as mock_load:
                mock_agent = Mock()
                mock_load.return_value = mock_agent

                agent = _load_agent_from_file(temp_path)

                assert agent == mock_agent
        finally:
            temp_path.unlink()

    def test_load_from_yaml_with_string_path(self) -> None:
        """Test loading from string path with YAML."""
        config_str = """
_type: zero-shot-react-description
llm_chain:
  _type: llm_chain
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(config_str)
            temp_path = f.name

        try:
            with patch("langchain.agents.loading.load_agent_from_config") as mock_load:
                mock_agent = Mock()
                mock_load.return_value = mock_agent

                agent = _load_agent_from_file(temp_path)

                assert agent == mock_agent
        finally:
            Path(temp_path).unlink()

    def test_load_unsupported_file_type(self) -> None:
        """Test error for unsupported file type."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Unsupported file type"):
                _load_agent_from_file(temp_path)
        finally:
            Path(temp_path).unlink()
