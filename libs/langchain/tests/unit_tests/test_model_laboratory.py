"""Test ModelLaboratory functionality."""

from io import StringIO
from unittest.mock import Mock, patch

import pytest
from langchain_core.language_models import BaseLLM
from langchain_core.prompts import PromptTemplate

from langchain.chains.base import Chain
from langchain.chains.llm import LLMChain
from langchain.model_laboratory import ModelLaboratory


@pytest.fixture
def mock_chain() -> Chain:
    """Create a mock chain."""
    chain = Mock(spec=Chain)
    chain.input_keys = ["input"]
    chain.output_keys = ["output"]
    chain.run.return_value = "test output"
    return chain


class TestModelLaboratoryInit:
    """Test ModelLaboratory initialization."""

    def test_init_with_valid_chains(self, mock_chain: Chain) -> None:
        """Test initialization with valid chains."""
        chains = [mock_chain, mock_chain]

        lab = ModelLaboratory(chains=chains)

        assert lab.chains == chains
        assert len(lab.chain_colors) == 2
        assert lab.names is None

    def test_init_with_names(self, mock_chain: Chain) -> None:
        """Test initialization with chain names."""
        chains = [mock_chain, mock_chain]
        names = ["Chain 1", "Chain 2"]

        lab = ModelLaboratory(chains=chains, names=names)

        assert lab.names == names

    def test_init_with_mismatched_names_length(self, mock_chain: Chain) -> None:
        """Test error when names length doesn't match chains."""
        chains = [mock_chain, mock_chain]
        names = ["Chain 1"]

        with pytest.raises(ValueError, match="Length of chains does not match"):
            ModelLaboratory(chains=chains, names=names)

    def test_init_with_non_chain_raises_error(self) -> None:
        """Test error when initialized with non-Chain object."""
        not_a_chain = "not a chain"

        with pytest.raises(
            ValueError, match="ModelLaboratory should now be initialized with Chains"
        ):
            ModelLaboratory(chains=[not_a_chain])

    def test_init_with_multiple_input_keys(self) -> None:
        """Test error when chain has multiple input keys."""
        chain = Mock(spec=Chain)
        chain.input_keys = ["input1", "input2"]
        chain.output_keys = ["output"]

        with pytest.raises(
            ValueError, match="Currently only support chains with one input variable"
        ):
            ModelLaboratory(chains=[chain])

    def test_init_with_multiple_output_keys_no_error(self) -> None:
        """Test that chain with multiple output keys doesn't raise (bug in source)."""
        chain = Mock(spec=Chain)
        chain.input_keys = ["input"]
        chain.output_keys = ["output1", "output2"]

        lab = ModelLaboratory(chains=[chain])
        assert lab.chains == [chain]

    def test_init_creates_chain_colors(self, mock_chain: Chain) -> None:
        """Test that chain colors are created."""
        chains = [mock_chain, mock_chain, mock_chain]

        lab = ModelLaboratory(chains=chains)

        assert len(lab.chain_colors) == 3
        assert "0" in lab.chain_colors
        assert "1" in lab.chain_colors
        assert "2" in lab.chain_colors


class TestModelLaboratoryFromLLMs:
    """Test ModelLaboratory.from_llms class method."""

    def test_from_llms_with_default_prompt(self) -> None:
        """Test creating from LLMs with default prompt."""
        mock_llm1 = Mock(spec=BaseLLM)
        mock_llm2 = Mock(spec=BaseLLM)

        with (
            patch.object(mock_llm1, "__str__", return_value="LLM 1"),
            patch.object(mock_llm2, "__str__", return_value="LLM 2"),
        ):
            lab = ModelLaboratory.from_llms(llms=[mock_llm1, mock_llm2])

            assert len(lab.chains) == 2
            assert all(isinstance(chain, LLMChain) for chain in lab.chains)
            assert lab.names == ["LLM 1", "LLM 2"]

    def test_from_llms_with_custom_prompt(self) -> None:
        """Test creating from LLMs with custom prompt."""
        mock_llm = Mock(spec=BaseLLM)

        custom_prompt = PromptTemplate(
            input_variables=["question"], template="Answer this: {question}"
        )

        with patch.object(mock_llm, "__str__", return_value="Test LLM"):
            lab = ModelLaboratory.from_llms(llms=[mock_llm], prompt=custom_prompt)

            assert len(lab.chains) == 1
            assert isinstance(lab.chains[0], LLMChain)
            assert lab.chains[0].prompt == custom_prompt

    def test_from_llms_creates_names_from_llm_strings(self) -> None:
        """Test that LLM string representations become names."""
        mock_llm1 = Mock(spec=BaseLLM)
        mock_llm2 = Mock(spec=BaseLLM)

        with (
            patch.object(mock_llm1, "__str__", return_value="OpenAI GPT-4"),
            patch.object(mock_llm2, "__str__", return_value="Anthropic Claude"),
        ):
            lab = ModelLaboratory.from_llms(llms=[mock_llm1, mock_llm2])

            assert lab.names == ["OpenAI GPT-4", "Anthropic Claude"]


class TestModelLaboratoryCompare:
    """Test ModelLaboratory.compare method."""

    def test_compare_prints_input_and_outputs(self, mock_chain: Chain) -> None:
        """Test that compare prints input and chain outputs."""
        chains = [mock_chain, mock_chain]
        lab = ModelLaboratory(chains=chains, names=["Chain A", "Chain B"])

        with patch("sys.stdout", new=StringIO()) as fake_out:
            lab.compare("test input")

            output = fake_out.getvalue()
            assert "Input:" in output
            assert "test input" in output

    def test_compare_calls_run_on_all_chains(self) -> None:
        """Test that compare calls run on all chains."""
        chain1 = Mock(spec=Chain)
        chain1.input_keys = ["input"]
        chain1.output_keys = ["output"]
        chain1.run.return_value = "output 1"

        chain2 = Mock(spec=Chain)
        chain2.input_keys = ["input"]
        chain2.output_keys = ["output"]
        chain2.run.return_value = "output 2"

        lab = ModelLaboratory(chains=[chain1, chain2])

        with patch("sys.stdout", new=StringIO()):
            lab.compare("test input")

        chain1.run.assert_called_once_with("test input")
        chain2.run.assert_called_once_with("test input")

    def test_compare_uses_names_when_provided(self) -> None:
        """Test that compare uses provided names."""
        chain1 = Mock(spec=Chain)
        chain1.input_keys = ["input"]
        chain1.output_keys = ["output"]
        chain1.run.return_value = "output 1"

        chain2 = Mock(spec=Chain)
        chain2.input_keys = ["input"]
        chain2.output_keys = ["output"]
        chain2.run.return_value = "output 2"

        with (
            patch.object(chain1, "__str__", return_value="Chain Object 1"),
            patch.object(chain2, "__str__", return_value="Chain Object 2"),
        ):
            lab = ModelLaboratory(
                chains=[chain1, chain2], names=["Custom Name 1", "Custom Name 2"]
            )

            with patch("sys.stdout", new=StringIO()) as fake_out:
                lab.compare("test")

                output = fake_out.getvalue()
                assert "Custom Name 1" in output
                assert "Custom Name 2" in output

    def test_compare_uses_str_when_no_names(self) -> None:
        """Test that compare uses str(chain) when no names provided."""
        chain = Mock(spec=Chain)
        chain.input_keys = ["input"]
        chain.output_keys = ["output"]
        chain.run.return_value = "output"

        with patch.object(chain, "__str__", return_value="LLMChain(llm=OpenAI())"):
            lab = ModelLaboratory(chains=[chain])

            with patch("sys.stdout", new=StringIO()) as fake_out:
                lab.compare("test")

                output = fake_out.getvalue()
                assert "LLMChain(llm=OpenAI())" in output

    def test_compare_with_multiple_chains(self) -> None:
        """Test comparing multiple chains."""
        chains = []
        for i in range(3):
            chain = Mock(spec=Chain)
            chain.input_keys = ["input"]
            chain.output_keys = ["output"]
            chain.run.return_value = f"output {i}"
            chains.append(chain)

        lab = ModelLaboratory(chains=chains, names=["A", "B", "C"])

        with patch("sys.stdout", new=StringIO()) as fake_out:
            lab.compare("test input")

            output = fake_out.getvalue()
            assert "output 0" in output
            assert "output 1" in output
            assert "output 2" in output
