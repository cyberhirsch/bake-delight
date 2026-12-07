"""Entry point of the packaged command line (bake-delight.exe): the CLI, and with `mcp` the MCP server."""
import sys

from bakedelight.cli import main

sys.exit(main())
