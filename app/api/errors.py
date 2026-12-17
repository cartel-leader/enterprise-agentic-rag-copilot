"""Expose stable error codes, never request bodies or provider exceptions."""

import logging
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.api.schemas import ApiError

log = logging.getLogger(__name__)
ERRORS = {
    400: ("bad_request", "Invalid request or unsupported file type"),
    401: ("unauthorized", "Missing or invalid API key"),
    404: ("not_found", "Resource not found"),
    405: ("method_not_allowed", "Method not allowed"),
    413: ("upload_too_large", "Upload too large"),
    422: ("invalid_input", "Request validation failed"),
    429: ("busy", "Query capacity reached"),
    500: ("internal_error", "Request failed"),
    503: ("unavailable", "Service unavailable"),
    504: ("timeout", "Query timed out"),
}


def error_response(request: Request, status: int, headers=None):
    code, message = ERRORS.get(status, ("request_error", "Request failed"))
    error = ApiError(code=code, message=message, trace_id=request.state.trace_id)
    return JSONResponse(error.model_dump(), status_code=status, headers=headers)


def install_handlers(app: FastAPI):
    @app.middleware("http")
    async def correlate(request: Request, call_next):
        request.state.trace_id = uuid4().hex
        try:
            response = await call_next(request)
        except Exception as exc:
            log.error(
                "Request failed trace_id=%s type=%s", request.state.trace_id, type(exc).__name__
            )
            response = error_response(request, 500)
        response.headers["X-Trace-ID"] = request.state.trace_id
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error_response(request, exc.status_code, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return error_response(request, 422)
