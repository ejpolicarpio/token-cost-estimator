from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    role: Role
    content: str


class TokenCount(BaseModel):
    """Tokens in a prompt, split by who is responsible for them.

    `content_tokens` is the caller's text; `overhead_tokens` is the chat
    template wrapped around it. Providers bill `total`.
    """

    content_tokens: int = Field(ge=0)
    overhead_tokens: int = Field(ge=0)

    @computed_field
    @property
    def total(self) -> int:
        return self.content_tokens + self.overhead_tokens


class CountRequest(BaseModel):
    model: str = Field(min_length=1, examples=["llama3.2:3b"])
    messages: list[Message] = Field(
        min_length=1,
        examples=[[{"role": "user", "content": "Say hello."}]],
    )


class CountResponse(BaseModel):
    model: str
    count: TokenCount
