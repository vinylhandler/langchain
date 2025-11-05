"""Test API chain functionality."""

from unittest.mock import Mock, patch

import pytest

from langchain.chains.api.base import (
    _check_in_allowed_domain,
    _extract_scheme_and_domain,
)


class TestExtractSchemeAndDomain:
    """Test URL scheme and domain extraction."""

    def test_extract_https_url(self) -> None:
        """Test extracting scheme and domain from HTTPS URL."""
        url = "https://api.example.com/v1/endpoint"
        scheme, domain = _extract_scheme_and_domain(url)

        assert scheme == "https"
        assert domain == "api.example.com"

    def test_extract_http_url(self) -> None:
        """Test extracting scheme and domain from HTTP URL."""
        url = "http://example.com:8080/path"
        scheme, domain = _extract_scheme_and_domain(url)

        assert scheme == "http"
        assert domain == "example.com:8080"

    def test_extract_with_subdomain(self) -> None:
        """Test extracting from URL with subdomain."""
        url = "https://api.v2.example.com/endpoint"
        scheme, domain = _extract_scheme_and_domain(url)

        assert scheme == "https"
        assert domain == "api.v2.example.com"

    def test_extract_simple_domain(self) -> None:
        """Test extracting from simple domain."""
        url = "https://example.com"
        scheme, domain = _extract_scheme_and_domain(url)

        assert scheme == "https"
        assert domain == "example.com"


class TestCheckInAllowedDomain:
    """Test domain allowlist checking."""

    def test_url_in_allowed_domains(self) -> None:
        """Test URL that is in allowed domains."""
        url = "https://api.example.com/endpoint"
        allowed_domains = ["https://api.example.com", "https://other.com"]

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is True

    def test_url_not_in_allowed_domains(self) -> None:
        """Test URL that is not in allowed domains."""
        url = "https://api.example.com/endpoint"
        allowed_domains = ["https://other.com", "https://another.com"]

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is False

    def test_scheme_mismatch(self) -> None:
        """Test URL with different scheme than allowed."""
        url = "http://api.example.com/endpoint"
        allowed_domains = ["https://api.example.com"]

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is False

    def test_domain_mismatch(self) -> None:
        """Test URL with different domain than allowed."""
        url = "https://different.example.com/endpoint"
        allowed_domains = ["https://api.example.com"]

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is False

    def test_subdomain_exact_match_required(self) -> None:
        """Test that subdomains must match exactly."""
        url = "https://api.example.com/endpoint"
        allowed_domains = ["https://example.com"]

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is False

    def test_empty_allowed_domains(self) -> None:
        """Test with empty allowed domains list."""
        url = "https://api.example.com/endpoint"
        allowed_domains = []

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is False

    def test_multiple_allowed_domains_match_second(self) -> None:
        """Test matching against multiple allowed domains."""
        url = "https://api.example.com/endpoint"
        allowed_domains = [
            "https://other.com",
            "https://api.example.com",
            "https://third.com",
        ]

        result = _check_in_allowed_domain(url, allowed_domains)

        assert result is True


@pytest.mark.requires("langchain_community")
class TestAPIChain:
    """Test APIChain class."""

    def test_api_chain_input_keys(self) -> None:
        """Test that APIChain has correct input keys."""
        from langchain_community.utilities.requests import TextRequestsWrapper

        from langchain.chains.api.base import APIChain

        with patch("langchain.chains.llm.LLMChain") as mock_llm_chain:
            mock_chain = Mock()
            mock_llm_chain.return_value = mock_chain

            api_chain = APIChain(
                api_request_chain=mock_chain,
                api_answer_chain=mock_chain,
                requests_wrapper=TextRequestsWrapper(),
                api_docs="test docs",
            )

            assert api_chain.input_keys == ["question"]

    def test_api_chain_output_keys(self) -> None:
        """Test that APIChain has correct output keys."""
        from langchain_community.utilities.requests import TextRequestsWrapper

        from langchain.chains.api.base import APIChain

        with patch("langchain.chains.llm.LLMChain") as mock_llm_chain:
            mock_chain = Mock()
            mock_llm_chain.return_value = mock_chain

            api_chain = APIChain(
                api_request_chain=mock_chain,
                api_answer_chain=mock_chain,
                requests_wrapper=TextRequestsWrapper(),
                api_docs="test docs",
            )

            assert api_chain.output_keys == ["output"]

    def test_api_chain_limit_to_domains_validation(self) -> None:
        """Test domain limit validation."""
        from langchain_community.utilities.requests import TextRequestsWrapper

        from langchain.chains.api.base import APIChain

        with patch("langchain.chains.llm.LLMChain") as mock_llm_chain:
            mock_chain = Mock()
            mock_llm_chain.return_value = mock_chain

            with pytest.raises(ValueError, match="You must specify"):
                APIChain(
                    api_request_chain=mock_chain,
                    api_answer_chain=mock_chain,
                    requests_wrapper=TextRequestsWrapper(),
                    api_docs="test docs",
                    limit_to_domains=[],
                )

    def test_api_chain_call_blocks_disallowed_url(self) -> None:
        """Test that APIChain blocks URLs not in allowed domains."""
        from langchain_community.utilities.requests import TextRequestsWrapper

        from langchain.chains.api.base import APIChain

        mock_request_chain = Mock()
        mock_request_chain.predict.return_value = "https://malicious.com/endpoint"

        mock_answer_chain = Mock()

        api_chain = APIChain(
            api_request_chain=mock_request_chain,
            api_answer_chain=mock_answer_chain,
            requests_wrapper=TextRequestsWrapper(),
            api_docs="test docs",
            limit_to_domains=["https://safe.com"],
        )

        with pytest.raises(ValueError, match="outside of allowed domains"):
            api_chain._call({"question": "test question"})

    def test_api_chain_chain_type(self) -> None:
        """Test that APIChain has correct chain type."""
        from langchain_community.utilities.requests import TextRequestsWrapper

        from langchain.chains.api.base import APIChain

        with patch("langchain.chains.llm.LLMChain") as mock_llm_chain:
            mock_chain = Mock()
            mock_llm_chain.return_value = mock_chain

            api_chain = APIChain(
                api_request_chain=mock_chain,
                api_answer_chain=mock_chain,
                requests_wrapper=TextRequestsWrapper(),
                api_docs="test docs",
            )

            assert api_chain._chain_type == "api_chain"
