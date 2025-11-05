"""Test structured output chain functionality."""

from typing import Optional
from unittest.mock import Mock

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from langchain.chains.structured_output.base import (
    create_openai_fn_runnable,
    create_structured_output_runnable,
    get_openai_output_parser,
)


class UserSchema(BaseModel):
    """Test schema for structured output."""

    name: str = Field(description="The name field")
    age: int = Field(description="The age field")
    email: Optional[str] = Field(default=None, description="Optional email")


class TestCreateOpenAIFnRunnable:
    """Test create_openai_fn_runnable function."""

    def test_create_with_pydantic_model(self) -> None:
        """Test creating runnable with Pydantic model."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind.return_value = mock_llm

        result = create_openai_fn_runnable(
            functions=[UserSchema],
            llm=mock_llm,
        )

        assert isinstance(result, Runnable)
        mock_llm.bind.assert_called_once()

    def test_create_with_dict_function(self) -> None:
        """Test creating runnable with dictionary function."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind.return_value = mock_llm

        function_dict = {
            "name": "test_function",
            "description": "A test function",
            "parameters": {
                "type": "object",
                "properties": {
                    "arg1": {"type": "string"},
                },
            },
        }

        result = create_openai_fn_runnable(
            functions=[function_dict],
            llm=mock_llm,
        )

        assert isinstance(result, Runnable)
        mock_llm.bind.assert_called_once()

    def test_create_with_prompt(self) -> None:
        """Test creating runnable with custom prompt."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind.return_value = mock_llm

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant."),
                ("user", "{input}"),
            ]
        )

        result = create_openai_fn_runnable(
            functions=[UserSchema],
            llm=mock_llm,
            prompt=prompt,
        )

        assert isinstance(result, Runnable)

    def test_create_with_custom_output_parser(self) -> None:
        """Test creating runnable with custom output parser."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind.return_value = mock_llm

        output_parser = PydanticOutputParser(pydantic_object=UserSchema)

        result = create_openai_fn_runnable(
            functions=[UserSchema],
            llm=mock_llm,
            output_parser=output_parser,
        )

        assert isinstance(result, Runnable)

    def test_create_without_enforcing_single_function(self) -> None:
        """Test creating runnable without enforcing single function."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind.return_value = mock_llm

        result = create_openai_fn_runnable(
            functions=[UserSchema],
            llm=mock_llm,
            enforce_single_function_usage=False,
        )

        assert isinstance(result, Runnable)


class TestCreateStructuredOutputRunnable:
    """Test create_structured_output_runnable function."""

    def test_create_with_pydantic_schema(self) -> None:
        """Test creating runnable with Pydantic schema."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind_tools = Mock(return_value=mock_llm)

        result = create_structured_output_runnable(
            output_schema=UserSchema,
            llm=mock_llm,
        )

        assert isinstance(result, Runnable)

    def test_create_with_dict_schema(self) -> None:
        """Test creating runnable with dictionary schema."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind_tools = Mock(return_value=mock_llm)

        schema_dict = {
            "name": "TestSchema",
            "description": "A test schema",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
            },
        }

        result = create_structured_output_runnable(
            output_schema=schema_dict,
            llm=mock_llm,
        )

        assert isinstance(result, Runnable)

    def test_create_with_prompt(self) -> None:
        """Test creating runnable with custom prompt."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind_tools = Mock(return_value=mock_llm)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a helpful assistant."),
                ("user", "{input}"),
            ]
        )

        result = create_structured_output_runnable(
            output_schema=UserSchema,
            llm=mock_llm,
            prompt=prompt,
        )

        assert isinstance(result, Runnable)

    def test_create_with_output_type_raw(self) -> None:
        """Test creating runnable with raw output type."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind_tools = Mock(return_value=mock_llm)

        result = create_structured_output_runnable(
            output_schema=UserSchema,
            llm=mock_llm,
            output_type="raw",
        )

        assert isinstance(result, Runnable)

    def test_create_with_mode_openai_tools(self) -> None:
        """Test creating runnable with openai-tools mode."""
        mock_llm = Mock(spec=Runnable)
        mock_bound_llm = Mock(spec=Runnable)
        mock_llm.bind = Mock(return_value=mock_bound_llm)

        result = create_structured_output_runnable(
            output_schema=UserSchema,
            llm=mock_llm,
            mode="openai-tools",
        )

        assert isinstance(result, Runnable)
        mock_llm.bind.assert_called_once()

    def test_create_with_mode_openai_functions(self) -> None:
        """Test creating runnable with openai-functions mode."""
        mock_llm = Mock(spec=Runnable)
        mock_llm.bind = Mock(return_value=mock_llm)

        result = create_structured_output_runnable(
            output_schema=UserSchema,
            llm=mock_llm,
            mode="openai-functions",
        )

        assert isinstance(result, Runnable)


class TestGetOpenAIOutputParser:
    """Test get_openai_output_parser function."""

    def test_get_parser_for_pydantic_single(self) -> None:
        """Test getting parser for single Pydantic schema."""
        parser = get_openai_output_parser([UserSchema])

        assert parser is not None
        from langchain_core.output_parsers.openai_functions import (
            PydanticOutputFunctionsParser,
        )

        assert isinstance(parser, PydanticOutputFunctionsParser)

    def test_get_parser_for_pydantic_multiple(self) -> None:
        """Test getting parser for multiple Pydantic schemas."""

        class SecondSchema(BaseModel):
            value: str

        parser = get_openai_output_parser([UserSchema, SecondSchema])

        assert parser is not None
        from langchain_core.output_parsers.openai_functions import (
            PydanticOutputFunctionsParser,
        )

        assert isinstance(parser, PydanticOutputFunctionsParser)

    def test_get_parser_for_dict_single(self) -> None:
        """Test getting parser for single dict schema."""
        schema_dict = {
            "name": "TestSchema",
            "description": "A test schema",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
            },
        }

        parser = get_openai_output_parser([schema_dict])

        assert parser is not None
        from langchain_core.output_parsers.openai_functions import (
            JsonOutputFunctionsParser,
        )

        assert isinstance(parser, JsonOutputFunctionsParser)

    def test_get_parser_for_dict_multiple(self) -> None:
        """Test getting parser for multiple dict schemas."""
        schema_dict1 = {
            "name": "Schema1",
            "description": "First schema",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
            },
        }
        schema_dict2 = {
            "name": "Schema2",
            "description": "Second schema",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                },
            },
        }

        parser = get_openai_output_parser([schema_dict1, schema_dict2])

        assert parser is not None
        from langchain_core.output_parsers.openai_functions import (
            JsonOutputFunctionsParser,
        )

        assert isinstance(parser, JsonOutputFunctionsParser)
