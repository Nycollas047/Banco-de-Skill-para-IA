from __future__ import annotations

import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ProviderError(Exception):
    def __init__(self, provider: str, status: str, message: str):
        super().__init__(message)
        self.provider = provider
        self.status = status


class SameHostHTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if new.scheme != "https" or old.netloc.lower() != new.netloc.lower() or new.username or new.password:
            raise HTTPError(req.full_url, code, "redirect rejected by host policy", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class JsonHttpClient:
    def __init__(self, user_agent: str = "UDRS/0.1",
                 timeout: float = 8.0, max_response_bytes: int = 1_500_000,
                 retries: int = 1, opener=None, sleeper=time.sleep):
        self.user_agent = user_agent
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes must be positive")
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.retries = max(0, min(retries, 1))
        self._opener = opener or build_opener(SameHostHTTPSRedirect())
        self._sleep = sleeper

    def request_json(self, provider: str, url: str, *, params: dict | None = None,
                     method: str = "GET", body: dict | None = None,
                     headers: dict[str, str] | None = None) -> dict | list:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ProviderError(provider, "invalid_url", "Only HTTPS provider URLs are allowed")
        if params:
            separator = "&" if parsed.query else "?"
            url += separator + urlencode(params, doseq=True)
        request_headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        request_headers.update(headers or {})
        encoded_body = None
        if body is not None:
            encoded_body = json.dumps(body).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
        request = Request(url, data=encoded_body, headers=request_headers, method=method)
        attempts = self.retries + 1
        for attempt in range(attempts):
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    raw = response.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    raise ProviderError(provider, "response_too_large", "Provider response exceeded size limit")
                try:
                    decoded = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ProviderError(provider, "invalid_response", "Provider returned invalid JSON") from exc
                if not isinstance(decoded, (dict, list)):
                    raise ProviderError(provider, "invalid_response", "Provider JSON response was not an object or list")
                return decoded
            except HTTPError as exc:
                exc.close()
                if exc.code == 404:
                    status = "not_found"
                elif exc.code == 401:
                    status = "authentication_required"
                elif exc.code == 429:
                    status = "rate_limited"
                elif exc.code == 403:
                    status = "rate_limited" if (exc.headers or {}).get("X-RateLimit-Remaining") == "0" else "forbidden"
                elif exc.code >= 500 and attempt + 1 < attempts:
                    self._sleep(0.2)
                    continue
                elif exc.code >= 500:
                    status = "provider_unavailable"
                else:
                    status = "http_error"
                raise ProviderError(provider, status, f"Provider returned HTTP {exc.code}") from exc
            except (TimeoutError, URLError) as exc:
                if attempt + 1 < attempts:
                    self._sleep(0.2)
                    continue
                raise ProviderError(provider, "network_timeout", "Provider request failed or timed out") from exc
        raise ProviderError(provider, "provider_unavailable", "Provider request did not complete")
