"""Simple assessment-facing facade for the two MCP tools."""

from src.mcp.server import comparecountries, getindicatordata, main

__all__ = ["getindicatordata", "comparecountries", "main"]