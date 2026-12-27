"""Stage a checked download on disk before sending headers."""

import shutil
import tempfile

from fastapi.responses import StreamingResponse

from .accounts import AccountError


class ModelResponse(StreamingResponse):
    """Keep the file open through the last send, including disconnects."""

    def __init__(self, file, headers):
        self.file = file
        headers["Content-Length"] = str(file.tell())
        file.seek(0)
        super().__init__(iter(lambda: file.read(64 * 1024), b""), media_type="application/zip", headers=headers)

    async def __call__(self, scope, receive, send):
        with self.file:
            await super().__call__(scope, receive, send)


def model_response(response, name, limit):
    # Check the limit before sending headers, even when Content-Length is missing.
    free = shutil.disk_usage(tempfile.gettempdir()).free
    size = getattr(response, "length", None)
    if isinstance(size, int):
        if size > limit:
            raise AccountError("TOO_LARGE", "This model is too large to download here.", 502)
        if free < 2 * size:
            raise AccountError("UNAVAILABLE", "Not enough temporary space for this model.", 503)
    output = tempfile.TemporaryFile()
    try:
        while chunk := response.read(64 * 1024):
            if output.tell() + len(chunk) > limit:
                raise AccountError("TOO_LARGE", "This model is too large to download here.", 502)
            if free < 2 * (output.tell() + len(chunk)):
                raise AccountError("UNAVAILABLE", "Not enough temporary space for this model.", 503)
            output.write(chunk)
            if len(chunk) < 64 * 1024 and getattr(response, "isclosed", lambda: False)():
                break
        if isinstance(size, int) and output.tell() != size:  # the connection ended early: http.client says nothing about it
            raise AccountError("UNAVAILABLE", "The model file didn't arrive in full. Try again in a minute.", 503)
        return ModelResponse(output, {"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})
    except BaseException:
        output.close()
        raise
