"""Shared-directory transport for multi-node SGLang scheduler control."""

import asyncio
import json
import time
import uuid

METHODS = frozenset({
    "ping", "graphs", "park", "release_gap", "prepare", "validate", "commit",
    "abort", "undo", "proof", "recapture", "reset", "witness_check", "status",
    "fingerprint", "at_base",
})
POLL_INTERVAL = 0.04


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as stream:
        json.dump(payload, stream)
    temporary.replace(path)


def request(folder, method, payload=None, timeout=120):
    request_id = uuid.uuid4().hex
    command = folder / f"{request_id}.request"
    reply = command.with_suffix(".reply")
    write(command, {"id": request_id, "method": method, "payload": payload})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if reply.is_file():
            result = json.loads(reply.read_text())
            reply.unlink()
            if result["id"] != request_id:
                raise RuntimeError("Incorrect response ID")
            return result["reply"]
        time.sleep(POLL_INTERVAL)
    command.unlink(missing_ok=True)
    raise TimeoutError(f"{folder.name}: {method} timed out")


def _commands(folder):
    for path in sorted(folder.glob("*.request")):
        try:
            command = json.loads(path.read_text())
            path.unlink()
        except FileNotFoundError:
            # A client can withdraw its request while the relay is polling.
            continue
        yield path.with_suffix(".reply"), command


def relay(folder, connection, stop):
    while not stop.is_set():
        for path, command in _commands(folder):
            if command["method"] not in METHODS:
                write(path, {"id": command["id"], "reply": {"ok": False, "error": "unknown method"}})
                continue
            connection.send(command)
            deadline = time.monotonic() + 180
            while not connection.poll(POLL_INTERVAL):
                if stop.is_set():
                    return
                if time.monotonic() >= deadline:
                    write(path, {
                        "id": command["id"],
                        "reply": {"ok": False, "error": "scheduler reply timed out"},
                    })
                    return
            try:
                reply = connection.recv()
            except (EOFError, OSError):
                if stop.is_set():
                    return
                raise
            if reply["id"] != command["id"]:
                raise RuntimeError(f"{folder.name}: scheduler returned an invalid response ID")
            write(path, reply)
        stop.wait(POLL_INTERVAL)


async def gap_dispatch(folder):
    from sglang.srt.entrypoints.http_server import get_global_state
    from sglang.srt.managers.io_struct import RpcReqInput

    while True:
        for path, command in _commands(folder):
            if command["method"] == "gap":
                manager = get_global_state().tokenizer_manager
                await manager._async_dispatch_to_scheduler(RpcReqInput(
                    method="rsipod_gap",
                    parameters={"gap_id": str(command["payload"]), "quiescent": True},
                ))
                reply = {"ok": True}
            else:
                reply = {"ok": False, "error": "unknown method"}
            write(path, {"id": command["id"], "reply": reply})
        await asyncio.sleep(POLL_INTERVAL)
