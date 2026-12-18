"""Producer-owned live lease verification for single-host Inkling NIXL handoffs."""

import hashlib
import json
import os
import socket
import socketserver
import struct
import threading


def receipt_key(ticket, history, receipt):
    body = json.dumps([ticket, history, receipt], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).digest()


def _address(root):
    # Linux abstract sockets have no stale filesystem entry after a producer exit.
    session = hashlib.sha256(bytes(root.resolve())).hexdigest()
    return b"\0rlt-pd-" + session.encode()


def _same_user(peer):
    credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", credentials)[1] == os.geteuid()


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(2)
        try:
            if not _same_user(self.request):
                return
            with self.request.makefile("rb") as f:
                message = f.read(33)
            accepted = len(message) == 33 and self.server.authority.validate(message)
            self.request.sendall(bytes([accepted]))
        except OSError:
            return


class ReceiptAuthority:
    """Retain proofs only while the producer owns the native sending lease."""

    def __init__(self, root, current_generation):
        self.current_generation = current_generation
        self.live = {}
        self.by_request = {}
        self.lock = threading.Lock()
        self.server = socketserver.UnixStreamServer(_address(root), _Handler)
        self.server.authority = self
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def publish(self, request_id, key, generation):
        with self.lock:
            if type(generation) is not int or generation != self.current_generation():
                raise ValueError("export no longer has the producer registration")
            if key in self.live or request_id in self.by_request:
                raise ValueError("duplicate live NIXL receipt")
            self.live[key] = (generation, False)
            self.by_request[request_id] = key

    def validate(self, message):
        mode, key = message[:1], message[1:]
        with self.lock:
            state = self.live.get(key)
            if state is None or state[0] != self.current_generation():
                return False
            generation, claimed = state
            if mode == b"C" and not claimed:
                self.live[key] = (generation, True)
                return True
            return mode == b"V" and claimed

    def retire(self, request_id):
        with self.lock:
            key = self.by_request.pop(request_id, None)
            self.live.pop(key, None)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.live.clear()
        self.by_request.clear()


def confirm_receipt(root, key, *, claim):
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(2)
            peer.connect(_address(root))
            if not _same_user(peer):
                return False
            peer.sendall((b"C" if claim else b"V") + key)
            return peer.recv(1) == b"\x01"
    except OSError:
        return False
