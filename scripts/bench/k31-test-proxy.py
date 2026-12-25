#!/usr/bin/env python3
"""k31-test-proxy: concurrency-limited reverse proxy for external testers.

Listens on 8101, forwards to 127.0.0.1:8100 (production vLLM).
- Global cap of 3 concurrent in-flight upstream requests (Semaphore).
- Beyond that: HTTP 429 after a short wait (2s).
- Streams SSE responses unbuffered (chat completions stream=true).
- Injects Authorization header so testers do not need the API key.
"""
import asyncio
import os

import aiohttp
from aiohttp import web

UPSTREAM = "http://127.0.0.1:8100"
MAX_CONC = int(os.environ.get("PROXY_MAX_CONC", "3"))
WAIT_SECS = float(os.environ.get("PROXY_WAIT_SECS", "2"))
API_KEY = os.environ["PROXY_API_KEY"]

SEM = asyncio.Semaphore(MAX_CONC)
HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
    "content-encoding", "content-length",
}


def clean_headers(headers):
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


async def handler(request: web.Request) -> web.StreamResponse:
    try:
        await asyncio.wait_for(SEM.acquire(), timeout=WAIT_SECS)
    except asyncio.TimeoutError:
        return web.json_response(
            {"error": f"test endpoint concurrency limit ({MAX_CONC}) reached, retry shortly"},
            status=429,
        )
    try:
        target = UPSTREAM + request.rel_url.path_qs
        headers = clean_headers(dict(request.headers))
        headers["Authorization"] = f"Bearer {API_KEY}"
        body = await request.read()
        timeout = aiohttp.ClientTimeout(total=None, connect=10, sock_read=3600)
        async with ClientSession(timeout=timeout) as session:
            async with session.request(
                request.method, target, headers=headers, data=body
            ) as upstream:
                resp = web.StreamResponse(
                    status=upstream.status,
                    headers=clean_headers(dict(upstream.headers)),
                )
                resp.content_type = upstream.content_type or "application/octet-stream"
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
    finally:
        SEM.release()


app = web.Application(client_max_size=64 * 1024 * 1024)
app.router.add_route("*", "/{tail:.*}", handler)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8101, print=None)
