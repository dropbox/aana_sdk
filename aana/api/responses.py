from typing import Any

import meteorjson
from fastapi.responses import JSONResponse

from aana.utils.json import jsonify


class AanaJSONResponse(JSONResponse):
    """Response class that uses meteorjson to serialize data.

    It has additional support for numpy arrays.
    """

    media_type = "application/json"
    option = None

    def __init__(
        self,
        content: Any,
        status_code: int = 200,
        option: int | None = meteorjson.OPT_SERIALIZE_NUMPY,
        **kwargs,
    ):
        """Initialize the response class with the meteorjson option."""
        self.option = option
        super().__init__(content, status_code, **kwargs)

    def render(self, content: Any) -> bytes:
        """Override the render method to use meteorjson.dumps instead of json.dumps."""
        return jsonify(content, option=self.option, as_bytes=True)


class AanaConcatenatedJSONResponse(AanaJSONResponse):
    """Response class that uses meteorjson to serialize data to Concatenated JSON format."""

    media_type = "application/json-seq"
