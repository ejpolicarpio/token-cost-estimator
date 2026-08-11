from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer

from src.models.counting import Message, Role, TokenCount
from src.services.counting.base import TokenizerUnavailable


class Llama3Counter:
    """Counts Llama 3.x prompts by rendering the chat template, then tokenizing.

    The template is transcribed from `POST /api/show` on Ollama. Rendering it
    reproduces Ollama's `prompt_eval_count` exactly -- verified against a live
    model in tests/integration/test_ollama_counts.py.
    """

    BOS = "<|begin_of_text|>"
    EOT = "<|eot_id|>"
    KNOWLEDGE_CUTOFF = "Cutting Knowledge Date: December 2023"

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_file(cls, path: Path) -> Llama3Counter:
        if not path.is_file():
            raise TokenizerUnavailable(
                f"Llama tokenizer not found at {path}. Run `just fetch-tokenizers`."
            )

        return cls(Tokenizer.from_file(str(path)))

    def count_text(self, text: str) -> int:
        # The template places its own BOS; let the tokenizer add a second and
        # every count is one too many.
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def count_messages(self, messages: Sequence[Message]) -> TokenCount:
        content = sum(self.count_text(message.content) for message in messages)
        total = self.count_text(self.render(messages))

        return TokenCount(content_tokens=content, overhead_tokens=total - content)

    def render(self, messages: Sequence[Message]) -> str:
        """The prompt string the model is actually handed."""
        system = next((m.content for m in messages if m.role is Role.SYSTEM), None)
        turns = [m for m in messages if m.role is not Role.SYSTEM]

        # The system block is emitted whether or not there is a system message.
        parts = [self.BOS, self._header(Role.SYSTEM), self.KNOWLEDGE_CUTOFF, "\n\n"]

        if system:
            parts.append(system)

        parts.append(self.EOT)

        for index, message in enumerate(turns):
            is_last = index == len(turns) - 1
            parts.append(self._header(message.role))
            parts.append(message.content)

            # A trailing assistant turn is a prefill, so it is left open for
            # the model to continue rather than terminated.
            if not (is_last and message.role is Role.ASSISTANT):
                parts.append(self.EOT)

        if turns and turns[-1].role is not Role.ASSISTANT:
            parts.append(self._header(Role.ASSISTANT))

        return "".join(parts)

    @staticmethod
    def _header(role: Role) -> str:
        return f"<|start_header_id|>{role.value}<|end_header_id|>\n\n"
