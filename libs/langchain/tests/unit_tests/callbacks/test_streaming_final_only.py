"""Test streaming callback handlers for final output only."""

from io import StringIO
from unittest.mock import Mock, patch

from langchain.callbacks.streaming_aiter_final_only import (
    AsyncFinalIteratorCallbackHandler,
)
from langchain.callbacks.streaming_stdout_final_only import (
    FinalStreamingStdOutCallbackHandler,
)


class TestFinalStreamingStdOutCallbackHandler:
    """Test FinalStreamingStdOutCallbackHandler."""

    def test_init_with_default_answer_prefix(self) -> None:
        """Test initialization with default answer prefix."""
        handler = FinalStreamingStdOutCallbackHandler()

        assert handler.answer_prefix_tokens == ["Final", "Answer", ":"]
        assert handler.strip_tokens is True
        assert handler.stream_prefix is False
        assert handler.answer_reached is False

    def test_init_with_custom_answer_prefix(self) -> None:
        """Test initialization with custom answer prefix."""
        custom_prefix = ["Result", "is"]
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=custom_prefix
        )

        assert handler.answer_prefix_tokens == custom_prefix

    def test_init_with_strip_tokens_false(self) -> None:
        """Test initialization with strip_tokens=False."""
        handler = FinalStreamingStdOutCallbackHandler(strip_tokens=False)

        assert handler.strip_tokens is False
        assert handler.answer_prefix_tokens_stripped == handler.answer_prefix_tokens

    def test_init_with_stream_prefix_true(self) -> None:
        """Test initialization with stream_prefix=True."""
        handler = FinalStreamingStdOutCallbackHandler(stream_prefix=True)

        assert handler.stream_prefix is True

    def test_append_to_last_tokens(self) -> None:
        """Test appending tokens to last_tokens list."""
        handler = FinalStreamingStdOutCallbackHandler()
        initial_len = len(handler.last_tokens)

        handler.append_to_last_tokens("test")

        assert handler.last_tokens[-1] == "test"
        assert handler.last_tokens_stripped[-1] == "test"
        assert len(handler.last_tokens) == initial_len

    def test_append_to_last_tokens_removes_oldest(self) -> None:
        """Test that appending removes oldest token when list is full."""
        handler = FinalStreamingStdOutCallbackHandler(answer_prefix_tokens=["A", "B"])

        handler.append_to_last_tokens("X")
        handler.append_to_last_tokens("Y")
        handler.append_to_last_tokens("Z")

        assert handler.last_tokens == ["Y", "Z"]

    def test_check_if_answer_reached_with_match(self) -> None:
        """Test checking if answer prefix is reached."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"]
        )

        handler.append_to_last_tokens("Final")
        handler.append_to_last_tokens("Answer")

        assert handler.check_if_answer_reached() is True

    def test_check_if_answer_reached_without_match(self) -> None:
        """Test checking when answer prefix not reached."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"]
        )

        handler.append_to_last_tokens("Some")
        handler.append_to_last_tokens("Text")

        assert handler.check_if_answer_reached() is False

    def test_check_if_answer_reached_with_strip_tokens(self) -> None:
        """Test checking with strip_tokens=True handles whitespace."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"],
            strip_tokens=True,
        )

        handler.append_to_last_tokens("  Final  ")
        handler.append_to_last_tokens("\nAnswer\n")

        assert handler.check_if_answer_reached() is True

    def test_check_if_answer_reached_without_strip_tokens(self) -> None:
        """Test checking with strip_tokens=False requires exact match."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"],
            strip_tokens=False,
        )

        handler.append_to_last_tokens("  Final  ")
        handler.append_to_last_tokens("Answer")

        assert handler.check_if_answer_reached() is False

    def test_on_llm_start_resets_answer_reached(self) -> None:
        """Test that on_llm_start resets answer_reached flag."""
        handler = FinalStreamingStdOutCallbackHandler()
        handler.answer_reached = True

        handler.on_llm_start(serialized={}, prompts=["test"])

        assert handler.answer_reached is False

    def test_on_llm_new_token_before_answer(self) -> None:
        """Test that tokens before answer are not printed."""
        handler = FinalStreamingStdOutCallbackHandler(answer_prefix_tokens=["Final"])

        with patch("sys.stdout", new=StringIO()) as fake_out:
            handler.on_llm_new_token("Some")
            handler.on_llm_new_token("text")

            assert fake_out.getvalue() == ""

    def test_on_llm_new_token_after_answer_without_prefix(self) -> None:
        """Test tokens after answer are printed (without prefix)."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final"],
            stream_prefix=False,
        )

        with patch("sys.stdout", new=StringIO()) as fake_out:
            handler.on_llm_new_token("Final")
            handler.on_llm_new_token("Answer")
            handler.on_llm_new_token("text")

            output = fake_out.getvalue()
            assert "Answer" in output
            assert "text" in output
            assert "Final" not in output

    def test_on_llm_new_token_after_answer_with_prefix(self) -> None:
        """Test tokens after answer including prefix are printed."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final"],
            stream_prefix=True,
        )

        with patch("sys.stdout", new=StringIO()) as fake_out:
            handler.on_llm_new_token("Final")
            handler.on_llm_new_token("Answer")

            output = fake_out.getvalue()
            assert "Final" in output
            assert "Answer" in output

    def test_on_llm_new_token_sets_answer_reached(self) -> None:
        """Test that answer_reached is set when prefix detected."""
        handler = FinalStreamingStdOutCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"]
        )

        with patch("sys.stdout", new=StringIO()):
            handler.on_llm_new_token("Final")
            assert handler.answer_reached is False

            handler.on_llm_new_token("Answer")
            assert handler.answer_reached is True


class TestAsyncFinalIteratorCallbackHandler:
    """Test AsyncFinalIteratorCallbackHandler."""

    def test_init_with_default_answer_prefix(self) -> None:
        """Test initialization with default answer prefix."""
        handler = AsyncFinalIteratorCallbackHandler()

        assert handler.answer_prefix_tokens == ["Final", "Answer", ":"]
        assert handler.strip_tokens is True
        assert handler.stream_prefix is False
        assert handler.answer_reached is False

    def test_init_with_custom_answer_prefix(self) -> None:
        """Test initialization with custom answer prefix."""
        custom_prefix = ["Result", "is"]
        handler = AsyncFinalIteratorCallbackHandler(answer_prefix_tokens=custom_prefix)

        assert handler.answer_prefix_tokens == custom_prefix

    def test_append_to_last_tokens(self) -> None:
        """Test appending tokens to last_tokens list."""
        handler = AsyncFinalIteratorCallbackHandler()
        initial_len = len(handler.last_tokens)

        handler.append_to_last_tokens("test")

        assert handler.last_tokens[-1] == "test"
        assert handler.last_tokens_stripped[-1] == "test"
        assert len(handler.last_tokens) == initial_len

    def test_check_if_answer_reached_with_match(self) -> None:
        """Test checking if answer prefix is reached."""
        handler = AsyncFinalIteratorCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"]
        )

        handler.append_to_last_tokens("Final")
        handler.append_to_last_tokens("Answer")

        assert handler.check_if_answer_reached() is True

    def test_check_if_answer_reached_without_match(self) -> None:
        """Test checking when answer prefix not reached."""
        handler = AsyncFinalIteratorCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"]
        )

        handler.append_to_last_tokens("Some")
        handler.append_to_last_tokens("Text")

        assert handler.check_if_answer_reached() is False

    async def test_on_llm_start_resets_flags(self) -> None:
        """Test that on_llm_start resets flags."""
        handler = AsyncFinalIteratorCallbackHandler()
        handler.answer_reached = True

        await handler.on_llm_start(serialized={}, prompts=["test"])

        assert handler.answer_reached is False

    async def test_on_llm_end_sets_done_when_answer_reached(self) -> None:
        """Test that on_llm_end sets done when answer was reached."""
        handler = AsyncFinalIteratorCallbackHandler()
        handler.answer_reached = True

        from langchain_core.outputs import LLMResult

        result = Mock(spec=LLMResult)

        await handler.on_llm_end(result)

    async def test_on_llm_new_token_before_answer(self) -> None:
        """Test that tokens before answer are not queued."""
        handler = AsyncFinalIteratorCallbackHandler(answer_prefix_tokens=["Final"])

        await handler.on_llm_new_token("Some")
        await handler.on_llm_new_token("text")

        assert handler.queue.qsize() == 0

    async def test_on_llm_new_token_after_answer_without_prefix(self) -> None:
        """Test tokens after answer are queued (without prefix)."""
        handler = AsyncFinalIteratorCallbackHandler(
            answer_prefix_tokens=["Final"],
            stream_prefix=False,
        )

        await handler.on_llm_new_token("Final")
        await handler.on_llm_new_token("Answer")
        await handler.on_llm_new_token("text")

        assert handler.queue.qsize() == 2
        assert handler.queue.get_nowait() == "Answer"
        assert handler.queue.get_nowait() == "text"

    async def test_on_llm_new_token_after_answer_with_prefix(self) -> None:
        """Test tokens after answer including prefix are queued."""
        handler = AsyncFinalIteratorCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"],
            stream_prefix=True,
        )

        await handler.on_llm_new_token("Final")
        await handler.on_llm_new_token("Answer")
        await handler.on_llm_new_token("text")

        assert handler.queue.qsize() == 3
        assert handler.queue.get_nowait() == "Final"
        assert handler.queue.get_nowait() == "Answer"
        assert handler.queue.get_nowait() == "text"

    async def test_on_llm_new_token_sets_answer_reached(self) -> None:
        """Test that answer_reached is set when prefix detected."""
        handler = AsyncFinalIteratorCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"]
        )

        await handler.on_llm_new_token("Final")
        assert handler.answer_reached is False

        await handler.on_llm_new_token("Answer")
        assert handler.answer_reached is True

    async def test_on_llm_new_token_with_strip_tokens(self) -> None:
        """Test token matching with strip_tokens=True."""
        handler = AsyncFinalIteratorCallbackHandler(
            answer_prefix_tokens=["Final", "Answer"],
            strip_tokens=True,
        )

        await handler.on_llm_new_token("  Final  ")
        await handler.on_llm_new_token("\nAnswer\n")

        assert handler.answer_reached is True
