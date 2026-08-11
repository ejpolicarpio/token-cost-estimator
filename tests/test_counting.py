import pytest

from src.models.counting import Message, Role, TokenCount
from src.services.counting import (
    CounterRegistry,
    Llama3Counter,
    OpenAICounter,
    TokenizerRule,
    TokenizerUnavailable,
    UnsupportedModel,
)
from tests.conftest import CASES


def messages(raw: list[dict[str, str]]) -> list[Message]:
    return [Message.model_validate(m) for m in raw]


class TestLlamaCounts:
    @pytest.mark.parametrize("case", CASES, ids=lambda c: c.label)
    def test_matches_the_number_the_model_reported(self, registry, case):
        counter = registry.for_model("llama3.2:3b")

        assert counter.count_messages(messages(case.messages)).total == case.llama_total

    def test_empty_prompt_is_all_overhead(self, registry):
        counter = registry.for_model("llama3.2:3b")

        count = counter.count_messages(messages([{"role": "user", "content": ""}]))

        assert count.content_tokens == 0
        assert count.overhead_tokens == 25

    def test_overhead_is_constant_across_content_length(self, registry):
        counter = registry.for_model("llama3.2:3b")

        overheads = {
            counter.count_messages(
                messages([{"role": "user", "content": text}])
            ).overhead_tokens
            for text in ["", "a", "Hello world", "x" * 500]
        }

        assert overheads == {25}

    def test_overhead_grows_with_turns(self, registry):
        counter = registry.for_model("llama3.2:3b")

        one = counter.count_messages(messages([{"role": "user", "content": "Hi"}]))
        three = counter.count_messages(
            messages(
                [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                    {"role": "user", "content": "Bye"},
                ]
            )
        )

        assert three.overhead_tokens > one.overhead_tokens

    def test_render_places_the_generation_header_last(self, registry):
        counter = registry.for_model("llama3.2:3b")

        rendered = counter.render(messages([{"role": "user", "content": "Hi"}]))

        assert rendered.startswith("<|begin_of_text|>")
        assert rendered.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_trailing_assistant_turn_is_left_open_for_prefill(self, registry):
        counter = registry.for_model("llama3.2:3b")

        rendered = counter.render(
            messages(
                [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hel"},
                ]
            )
        )

        assert rendered.endswith("Hel")

    def test_missing_vocabulary_names_the_fix(self, tmp_path):
        with pytest.raises(TokenizerUnavailable, match="fetch-tokenizers"):
            Llama3Counter.from_file(tmp_path / "nope.json")


class TestOpenAICounts:
    def test_applies_the_documented_envelope_rule(self):
        counter = OpenAICounter.for_encoding("o200k_base")

        count = counter.count_messages(messages([{"role": "user", "content": "Hello"}]))

        # 3 priming + 3 delimiters + 1 role token
        assert count.overhead_tokens == 7
        assert count.content_tokens == 1

    def test_counts_a_literal_special_token_as_text(self):
        counter = OpenAICounter.for_encoding("o200k_base")

        assert counter.count_text("<|endoftext|>") > 1

    @pytest.mark.parametrize(
        ("text", "o200k", "cl100k"),
        [
            ("こんにちは世界", 2, 4),
            ("🙂🙂🙂", 3, 6),
            ("supercalifragilisticexpialidocious", 10, 11),
            # Plain English is where the two agree, which is why picking the
            # wrong encoding is easy to miss until a non-English caller arrives.
            ("The quick brown fox jumps over the lazy dog.", 10, 10),
        ],
    )
    def test_the_two_encodings_are_not_interchangeable(self, text, o200k, cl100k):
        assert OpenAICounter.for_encoding("o200k_base").count_text(text) == o200k
        assert OpenAICounter.for_encoding("cl100k_base").count_text(text) == cl100k


class TestRegistry:
    def test_longest_prefix_wins(self, registry):
        # gpt-4o must not resolve through the gpt-4 rule: different vocabulary.
        assert registry.for_model("gpt-4o") is not registry.for_model("gpt-4")

    def test_dated_and_sized_variants_resolve(self, registry):
        assert registry.for_model("gpt-4o-2024-08-06") is registry.for_model("gpt-4o")
        assert registry.for_model("llama3.2:1b") is registry.for_model("llama3.2:3b")

    def test_names_are_normalised(self, registry):
        assert registry.for_model("  GPT-4O  ") is registry.for_model("gpt-4o")

    def test_counters_are_built_once(self, registry):
        assert registry.for_model("gpt-4o") is registry.for_model("gpt-4o-mini")

    def test_unknown_model_raises_rather_than_guessing(self, registry):
        with pytest.raises(UnsupportedModel):
            registry.for_model("claude-opus-4")

    def test_anthropic_is_not_supported(self, registry):
        assert not registry.supports("claude-sonnet-4")

    def test_build_is_deferred_until_the_model_is_asked_for(self):
        built = []

        def build():
            built.append(1)
            return OpenAICounter.for_encoding("cl100k_base")

        registry = CounterRegistry([TokenizerRule("x", build)])
        assert built == []

        registry.for_model("x-1")
        assert built == [1]


class TestTokenCount:
    def test_total_is_the_sum(self):
        assert TokenCount(content_tokens=10, overhead_tokens=25).total == 35

    def test_total_is_serialised(self):
        assert (
            TokenCount(content_tokens=1, overhead_tokens=2).model_dump()["total"] == 3
        )

    def test_negative_counts_are_rejected(self):
        with pytest.raises(ValueError):
            TokenCount(content_tokens=-1, overhead_tokens=0)


class TestRoles:
    def test_unknown_role_is_rejected(self):
        with pytest.raises(ValueError):
            Message.model_validate({"role": "root", "content": "hi"})

    def test_roles_are_the_three_the_template_knows(self):
        assert {r.value for r in Role} == {"system", "user", "assistant"}
