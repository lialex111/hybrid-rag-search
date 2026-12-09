"""Metadata filters shared by API, retrieval, and query rewriting."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


FilterValue = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class RetrievalFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: FilterValue | None = Field(
        description="Exact corpus source, such as 'python' or 'postgresql'."
    )
    section: FilterValue | None = Field(
        description="Exact document section title or heading path."
    )
    version: FilterValue | None = Field(
        description="Exact documentation version."
    )

    @property
    def is_active(self) -> bool:
        return any((self.source, self.section, self.version))
