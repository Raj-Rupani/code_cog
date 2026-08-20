"""Demonstrate one MCP tool call, or run the MCP server with --server."""

import sys

from src.mcp.server import comparecountries, main

if "--server" in sys.argv:
	main()
else:
	print(comparecountries("NY.GDP.PCAP.CD", ["IN", "KE"], 2023))