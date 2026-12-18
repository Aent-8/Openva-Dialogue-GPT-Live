"""Lightweight symmetric UDP relay for WebRTC across a login node.

Runs on the dual-homed login node (public/campus IP + private GPU LAN IP).
Listens on a private HTTP control port so GPU nodes can dynamically register
ephemeral aiortc UDP ports without root privileges or coturn.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import time
from typing import Any


def _tune_udp_socket(transport: asyncio.DatagramTransport, buf_bytes: int = 2 * 1024 * 1024) -> None:
    sock = transport.get_extra_info("socket")
    if sock is None:
        return
    for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, buf_bytes)
        except OSError:
            pass


class _PeerForwardProtocol(asyncio.DatagramProtocol):
    def __init__(self, public_transport: asyncio.DatagramTransport, client_addr: tuple[str, int], touch_cb):
        self._public_transport = public_transport
        self._client_addr = client_addr
        self._touch_cb = touch_cb

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._touch_cb()
        if not self._public_transport.is_closing():
            self._public_transport.sendto(data, self._client_addr)


class _PublicRelayProtocol(asyncio.DatagramProtocol):
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        internal_bind_ip: str,
        target_host: str,
        target_port: int,
    ):
        self._loop = loop
        self._internal_bind_ip = internal_bind_ip
        self._target = (target_host, target_port)
        self.transport: asyncio.DatagramTransport | None = None
        self._peers: dict[tuple[str, int], asyncio.DatagramTransport] = {}
        self._pending: dict[tuple[str, int], list[bytes]] = {}
        self.last_active = time.monotonic()

    def touch(self) -> None:
        self.last_active = time.monotonic()

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self.touch()
        peer_tr = self._peers.get(addr)
        if peer_tr is not None and not peer_tr.is_closing():
            peer_tr.sendto(data, self._target)
            return
        pending = self._pending.get(addr)
        if pending is not None:
            if len(pending) < 64:
                pending.append(data)
            return
        self._pending[addr] = [data]
        self._loop.create_task(self._open_peer_socket(addr))

    async def _open_peer_socket(self, client_addr: tuple[str, int]) -> None:
        assert self.transport is not None
        try:
            tr, _ = await self._loop.create_datagram_endpoint(
                lambda: _PeerForwardProtocol(self.transport, client_addr, self.touch),
                local_addr=(self._internal_bind_ip, 0),
            )
        except Exception:
            self._pending.pop(client_addr, None)
            return
        _tune_udp_socket(tr)
        self._peers[client_addr] = tr
        queued = self._pending.pop(client_addr, [])
        for pkt in queued:
            tr.sendto(pkt, self._target)

    def close(self) -> None:
        for tr in list(self._peers.values()):
            if not tr.is_closing():
                tr.close()
        self._peers.clear()
        self._pending.clear()
        if self.transport is not None and not self.transport.is_closing():
            self.transport.close()


class UDPRelayManager:
    def __init__(self, loop: asyncio.AbstractEventLoop, public_bind_ip: str, internal_bind_ip: str):
        self._loop = loop
        self._public_bind_ip = public_bind_ip
        self._internal_bind_ip = internal_bind_ip
        self._relays: dict[tuple[str, int], tuple[int, _PublicRelayProtocol]] = {}

    async def register(self, target_host: str, target_port: int) -> int:
        key = (target_host, int(target_port))
        existing = self._relays.get(key)
        if existing is not None:
            pub_port, proto = existing
            proto.touch()
            return pub_port

        # Prefer matching the exact port number; fall back to ephemeral if busy.
        proto = _PublicRelayProtocol(self._loop, self._internal_bind_ip, target_host, int(target_port))
        try:
            tr, _ = await self._loop.create_datagram_endpoint(
                lambda: proto,
                local_addr=(self._public_bind_ip, int(target_port)),
            )
        except OSError:
            tr, _ = await self._loop.create_datagram_endpoint(
                lambda: proto,
                local_addr=(self._public_bind_ip, 0),
            )
        _tune_udp_socket(tr)
        pub_port = int(tr.get_extra_info("sockname")[1])
        self._relays[key] = (pub_port, proto)
        print(
            f"[UDP-RELAY] registered {self._public_bind_ip}:{pub_port} <-> {target_host}:{target_port}",
            flush=True,
        )
        return pub_port

    def unregister(self, target_host: str, target_port: int) -> bool:
        key = (target_host, int(target_port))
        item = self._relays.pop(key, None)
        if item is None:
            return False
        pub_port, proto = item
        proto.close()
        print(f"[UDP-RELAY] closed {self._public_bind_ip}:{pub_port} <-> {target_host}:{target_port}", flush=True)
        return True

    def gc_idle(self, max_idle_sec: float = 600.0) -> int:
        now = time.monotonic()
        stale = [k for k, (_, proto) in self._relays.items() if now - proto.last_active > max_idle_sec]
        for key in stale:
            self.unregister(*key)
        return len(stale)

    def close_all(self) -> None:
        for key in list(self._relays.keys()):
            self.unregister(*key)


async def _handle_http(manager: UDPRelayManager, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        header_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        header_text = header_bytes.decode("utf-8", errors="replace")
        lines = header_text.split("\r\n")
        method, path, *_ = lines[0].split(" ")
        content_len = 0
        for line in lines[1:]:
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        body = await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0) if content_len > 0 else b""
        payload: dict[str, Any] = json.loads(body.decode("utf-8")) if body else {}

        status = "200 OK"
        if method == "GET" and path == "/health":
            resp_obj: dict[str, Any] = {"status": "ok", "active_relays": len(manager._relays)}
        elif method == "POST" and path == "/register":
            pub_port = await manager.register(str(payload["target_host"]), int(payload["target_port"]))
            resp_obj = {"public_port": pub_port}
        elif method == "POST" and path == "/unregister":
            removed = manager.unregister(str(payload["target_host"]), int(payload["target_port"]))
            resp_obj = {"removed": removed}
        else:
            status = "404 Not Found"
            resp_obj = {"error": "not found"}

        resp_bytes = json.dumps(resp_obj).encode("utf-8")
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(resp_bytes)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + resp_bytes
        )
        await writer.drain()
    except Exception as exc:
        err = json.dumps({"error": repr(exc)}).encode("utf-8")
        writer.write(
            f"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + err
        )
        await writer.drain()
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def _run_server(args: argparse.Namespace) -> None:
    loop = asyncio.get_running_loop()
    manager = UDPRelayManager(loop, args.public_bind_ip, args.internal_bind_ip)
    server = await asyncio.start_server(
        lambda r, w: _handle_http(manager, r, w),
        host=args.control_host,
        port=args.control_port,
    )
    print(
        f"[UDP-RELAY] control=http://{args.control_host}:{args.control_port} "
        f"public_bind={args.public_bind_ip} internal_bind={args.internal_bind_ip}",
        flush=True,
    )

    async def gc_loop():
        while True:
            await asyncio.sleep(60.0)
            manager.gc_idle(600.0)

    gc_task = asyncio.create_task(gc_loop())
    try:
        async with server:
            await server.serve_forever()
    finally:
        gc_task.cancel()
        manager.close_all()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight symmetric UDP relay for WebRTC")
    parser.add_argument("--control-host", default="127.0.0.1")
    parser.add_argument("--control-port", type=int, default=18999)
    parser.add_argument("--public-bind-ip", default="0.0.0.0")
    parser.add_argument("--internal-bind-ip", default="127.0.0.1")
    asyncio.run(_run_server(parser.parse_args()))


if __name__ == "__main__":
    main()
