"""Launch and exercise a four-process Ascend 2P2D deployment."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vllm_rlt.kv_transfer.config import PDConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prefill-devices", nargs="+", type=int, default=(0, 1))
    parser.add_argument("--decode-devices", nargs="+", type=int, default=(2, 3))
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29600)
    parser.add_argument("--hccl-if-ip", default=os.environ.get("HCCL_IF_IP"))
    parser.add_argument("--hccl-socket-ifname", default=os.environ.get("HCCL_SOCKET_IFNAME"))
    parser.add_argument("--prefill-ports", nargs="+", type=int, default=(8100, 8101))
    parser.add_argument("--decode-ports", nargs="+", type=int, default=(8200, 8201))
    parser.add_argument("--proxy-host", default="127.0.0.1")
    parser.add_argument("--proxy-port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="ouro")
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--log-dir", type=Path, default=Path("/tmp/rlt-ascend-pd"))
    parser.add_argument("--no-launch", action="store_true")
    return parser.parse_args()


def _manifest(args: argparse.Namespace, config: PDConfig) -> dict[str, object]:
    return {
        "model": args.model,
        "served_model_name": args.served_model_name,
        "prefill_devices": config.prefill_devices,
        "decode_devices": config.decode_devices,
        "master": {"addr": config.master_addr, "port": config.master_port},
        "pairs": [
            {
                "pair_index": i,
                "prefill_port": args.prefill_ports[i],
                "decode_port": args.decode_ports[i],
            }
            for i in range(len(config.prefill_devices))
        ],
        "proxy": {"host": args.proxy_host, "port": args.proxy_port},
        "hccl": {"if_ip": args.hccl_if_ip, "socket_ifname": args.hccl_socket_ifname},
        "request": {"greedy": True, "remote_semantics": "KV + Prefill sampled first token"},
    }


def _request_json(url: str, payload: dict[str, object], timeout: float) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _tokenize(url: str, model: str, prompt: str | list[int], timeout: float) -> list[int]:
    result = _request_json(
        f"{url}/tokenize",
        {"model": model, "prompt": prompt},
        timeout,
    )
    tokens = result.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
        raise ValueError("tokenizer did not return token IDs")
    return tokens


class _ProxyHandler(BaseHTTPRequestHandler):
    server: _ProxyServer

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._write(200, {"status": "ok"})
        else:
            self._write(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/completions":
            self._write(404, {"error": "only /v1/completions is supported"})
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._write(200, self.server.complete(payload))
        except (ValueError, KeyError, urllib.error.URLError, TimeoutError) as error:
            self._write(502, {"error": str(error)})

    def _write(self, status: int, body: dict[str, object]) -> None:
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:
        print(format % args, file=sys.stderr)


class _ProxyServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], args: argparse.Namespace) -> None:
        super().__init__(address, _ProxyHandler)
        self.args = args
        self._next_pair = 0
        self._pair_locks = [threading.Lock() for _ in args.prefill_ports]

    def complete(self, payload: dict[str, object]) -> dict[str, object]:
        if payload.get("stream"):
            raise ValueError("streaming is not supported by the 2P2D proxy")
        prompt = payload.get("prompt")
        if not isinstance(prompt, (str, list)):
            raise ValueError("prompt must be text or token IDs")
        max_tokens = int(payload.get("max_tokens") or 16)
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        pair = self._next_pair % len(self.args.prefill_ports)
        self._next_pair += 1
        with self._pair_locks[pair]:
            return self._complete_pair(payload, pair, prompt, max_tokens)

    def _complete_pair(
        self,
        payload: dict[str, object],
        pair: int,
        prompt: str | list[int],
        max_tokens: int,
    ) -> dict[str, object]:
        request_id = f"rlt-pd-{uuid.uuid4().hex}"
        prefill_url = f"http://{self.args.proxy_host}:{self.args.prefill_ports[pair]}"
        decode_url = f"http://{self.args.proxy_host}:{self.args.decode_ports[pair]}"
        prompt_ids = (
            [int(token) for token in prompt]
            if isinstance(prompt, list)
            else _tokenize(
                prefill_url, self.args.served_model_name, prompt, self.args.request_timeout
            )
        )
        prefill_payload = dict(payload)
        prefill_payload.update(
            model=self.args.served_model_name,
            request_id=request_id,
            max_tokens=1,
            temperature=0,
            return_token_ids=True,
            stream=False,
            kv_transfer_params={
                "transfer_id": request_id,
                "remote_request_id": request_id,
            },
        )
        prefill_error: list[BaseException] = []
        prefill_result: list[dict[str, object]] = []

        def run_prefill() -> None:
            try:
                prefill_result.append(
                    _request_json(
                        f"{prefill_url}/v1/completions",
                        prefill_payload,
                        self.args.request_timeout,
                    )
                )
            except BaseException as error:
                prefill_error.append(error)

        prefill_thread = threading.Thread(target=run_prefill, daemon=True)
        prefill_thread.start()
        prefill_thread.join(timeout=self.args.request_timeout)
        if prefill_thread.is_alive():
            raise TimeoutError("Prefill request did not finish")
        if prefill_error:
            raise prefill_error[0]
        try:
            first_token = int(prefill_result[0]["choices"][0]["token_ids"][0])
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Prefill did not return its sampled first token") from error
        decode_payload = dict(payload)
        decode_payload.update(
            model=self.args.served_model_name,
            request_id=request_id,
            prompt=prompt_ids,
            max_tokens=max_tokens,
            temperature=0,
            return_token_ids=True,
            stream=False,
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_num_tokens": len(prompt_ids),
                "transfer_id": request_id,
                "remote_request_id": request_id,
                "remote_first_token_id": first_token,
            },
        )
        decoded = _request_json(
            f"{decode_url}/v1/completions",
            decode_payload,
            self.args.request_timeout,
        )
        return decoded


def _serve_command(args: argparse.Namespace, *, role: str, pair: int, port: int) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm_rlt.entrypoints.cli",
        "serve",
        args.model,
        "--host",
        args.proxy_host,
        "--port",
        str(port),
        "--served-model-name",
        args.served_model_name,
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--rlt-pd",
        "--rlt-pd-prefill-devices",
        ",".join(map(str, args.prefill_devices)),
        "--rlt-pd-decode-devices",
        ",".join(map(str, args.decode_devices)),
        "--rlt-pd-device-type",
        "npu",
        "--rlt-pd-backend",
        "HCCL",
        "--rlt-pd-role",
        role,
        "--rlt-pd-master-addr",
        args.master_addr,
        "--rlt-pd-master-port",
        str(args.master_port),
        "--rlt-pd-pair-index",
        str(pair),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "HcclConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": "vllm_rlt.kv_transfer.hccl_connector",
            }
        ),
    ]
    if args.max_model_len is not None:
        command.extend(["--max-model-len", str(args.max_model_len)])
    return command


def _is_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
            return True
    except (OSError, urllib.error.URLError):
        return False


def _wait_ready(ports: list[int], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(_is_ready(port) for port in ports):
            return
        time.sleep(1)
    raise TimeoutError(f"services did not become ready on ports {ports}")


def _handle_shutdown(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    args = parse_args()
    if len(args.prefill_devices) != len(args.decode_devices):
        raise SystemExit("Prefill and Decode device counts must match")
    if len(args.prefill_ports) != len(args.prefill_devices) or len(args.decode_ports) != len(
        args.decode_devices
    ):
        raise SystemExit("one prefill/decode port is required per pair")
    config = PDConfig(
        prefill_devices=tuple(args.prefill_devices),
        decode_devices=tuple(args.decode_devices),
        device_type="npu",
        backend="HCCL",
        master_addr=args.master_addr,
        master_port=args.master_port,
        startup_timeout=args.startup_timeout,
    )
    manifest = _manifest(args, config)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if args.no_launch:
        return
    args.log_dir.mkdir(parents=True, exist_ok=True)
    processes: list[subprocess.Popen[bytes]] = []
    signal.signal(signal.SIGTERM, _handle_shutdown)
    try:
        for pair, device in enumerate(config.prefill_devices):
            for role, selected_device, port in (
                ("prefill", device, args.prefill_ports[pair]),
                ("decode", config.decode_devices[pair], args.decode_ports[pair]),
            ):
                env = os.environ.copy()
                env.update(
                    VLLM_PLUGINS=(
                        "rlt,ascend,ascend_kv_connector,ascend_model_loader,"
                        "ascend_service_profiling,ascend_model"
                    ),
                    VLLM_USE_V1="1",
                    VLLM_TARGET_DEVICE="npu",
                    ASCEND_RT_VISIBLE_DEVICES=str(selected_device),
                    PYTHONPATH=os.pathsep.join(
                        filter(
                            None,
                            (
                                str(Path(__file__).resolve().parents[1]),
                                "/data/disk/lh/vllm-ascend",
                                env.get("PYTHONPATH", ""),
                            ),
                        )
                    ),
                )
                if args.hccl_if_ip:
                    env.update(
                        VLLM_HOST_IP=args.hccl_if_ip,
                        HCCL_IF_IP=args.hccl_if_ip,
                    )
                if args.hccl_socket_ifname:
                    env.update(
                        HCCL_SOCKET_IFNAME=args.hccl_socket_ifname,
                        GLOO_SOCKET_IFNAME=args.hccl_socket_ifname,
                        TP_SOCKET_IFNAME=args.hccl_socket_ifname,
                    )
                env.setdefault("HCCL_OP_EXPANSION_MODE", "AIV")
                env.setdefault("HCCL_BUFFSIZE", "400")
                env.setdefault("TEST_MF_TRANSPORT_FULL_MESH", "1")
                log = (args.log_dir / f"{role}-{pair}.log").open("w")
                processes.append(
                    subprocess.Popen(
                        _serve_command(args, role=role, pair=pair, port=port),
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        _wait_ready([*args.prefill_ports, *args.decode_ports], args.startup_timeout)
        print(f"2P2D proxy listening on http://{args.proxy_host}:{args.proxy_port}")
        _ProxyServer((args.proxy_host, args.proxy_port), args).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            process.send_signal(signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
