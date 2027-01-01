"""Loading local documents into normalized :class:`~ragforge.contracts.Document` objects."""

from ragforge.ingestion.discovery import InputFile, discover
from ragforge.ingestion.loaders import (
    HtmlLoader,
    LoaderRegistry,
    MarkdownLoader,
    PdfLoader,
    TextLoader,
    default_loaders,
)

__all__ = [
    "HtmlLoader",
    "InputFile",
    "LoaderRegistry",
    "MarkdownLoader",
    "PdfLoader",
    "TextLoader",
    "default_loaders",
    "discover",
]
