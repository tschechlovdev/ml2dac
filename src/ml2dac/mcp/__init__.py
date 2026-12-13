"""ML2DAC for agents: an MCP server (``ml2dac-mcp``) around :class:`ML2DACService`.

The service has no MCP dependency; the server module needs the optional extra
``pip install "ml2dac[mcp]"``.
"""

from ml2dac.mcp.service import GUIDE, ML2DACService

__all__ = ["GUIDE", "ML2DACService"]
