from requests import HTTPError, Response

from frontend.http_client import format_request_error


def make_response(status_code: int, body: bytes, content_type: str = "application/json") -> Response:
    response = Response()
    response.status_code = status_code
    response._content = body
    response.headers["Content-Type"] = content_type
    response.url = "http://127.0.0.1:8000/test"
    return response


def test_format_request_error_prefers_backend_detail():
    response = make_response(
        502,
        b'{"detail":"Service composition failed: Model response is not valid JSON"}',
    )
    error = HTTPError("502 Server Error", response=response)

    message = format_request_error(error)

    assert message == "Backend request failed: Service composition failed: Model response is not valid JSON"


def test_format_request_error_falls_back_to_http_error_string():
    response = make_response(502, b"bad gateway", content_type="text/plain")
    error = HTTPError("502 Server Error: Bad Gateway for url", response=response)

    message = format_request_error(error)

    assert message == "Backend request failed: 502 Server Error: Bad Gateway for url"
