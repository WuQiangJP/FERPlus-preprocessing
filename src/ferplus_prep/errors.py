"""Exception types raised by ferplus_prep."""

from __future__ import annotations


class FerPlusError(Exception):
    """Base class for all package errors."""


class LayoutError(FerPlusError):
    """The raw inputs do not match the expected FER2013 / FER+ layout."""


class AnnotationParseError(FerPlusError):
    """A label CSV row could not be parsed."""


class ImageDecodeError(FerPlusError):
    """A pixel blob could not be turned into an image."""


class ValidationError(FerPlusError):
    """Integrity validation failed; details live in the report."""
