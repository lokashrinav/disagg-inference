import asyncio
import struct
import logging
import msgpack
import torch
from typing import Dict, Tuple, Optional, Callable, Awaitable

log = logging.getLogger(__name__)

HEADER_FMT = "!IQ"  # msg_type (4 bytes) + payload_length (8 bytes)
HEADER_SIZE = struct.calcsize(HEADER_FMT)

MSG_KV_META = 1
MSG_KV_TENSOR = 2
MSG_ACK = 3
MSG_PING = 4


async def _send_msg(writer: asyncio.StreamWriter, msg_type: int, data: bytes):
    header = struct.pack(HEADER_FMT, msg_type, len(data))
    writer.write(header + data)
    await writer.drain()


async def _recv_msg(
    reader: asyncio.StreamReader,
) -> Tuple[int, bytes]:
    header = await reader.readexactly(HEADER_SIZE)
    msg_type, length = struct.unpack(HEADER_FMT, header)
    data = await reader.readexactly(length)
    return msg_type, data


class TransferServer:
    """Receives KV cache data from prefill nodes.

    Runs an asyncio TCP server. When a full transfer arrives, calls the
    registered handler with (seq_id, layer_kv_dict).
    """

    def __init__(self, host: str, port: int, handler: Callable):
        self.host = host
        self.port = port
        self.handler = handler
        self._server: Optional[asyncio.AbstractServer] = None

    async def start(self):
        self._server = await asyncio.start_server(
            self._on_connect, self.host, self.port,
        )
        addr = self._server.sockets[0].getsockname()
        log.info(f"transfer server listening on {addr}")

    async def stop(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    async def _on_connect(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ):
        peer = writer.get_extra_info("peername")
        log.debug(f"incoming connection from {peer}")
        try:
            await self._handle_transfer(reader, writer)
        except (asyncio.IncompleteReadError, ConnectionResetError) as e:
            log.warning(f"connection from {peer} dropped: {e}")
        finally:
            writer.close()

    async def _handle_transfer(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ):
        # first message: metadata
        msg_type, meta_bytes = await _recv_msg(reader)
        assert msg_type == MSG_KV_META
        meta = msgpack.unpackb(meta_bytes, raw=False)

        seq_id = meta["seq_id"]
        seq_len = meta["seq_len"]
        num_layers = meta["num_layers"]
        num_kv_heads = meta["num_kv_heads"]
        head_dim = meta["head_dim"]
        dtype_str = meta["dtype"]
        layer_indices = meta["layer_indices"]

        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype_str]

        layer_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        for layer_idx in layer_indices:
            # receive K tensor
            msg_type, k_bytes = await _recv_msg(reader)
            assert msg_type == MSG_KV_TENSOR
            k = torch.frombuffer(bytearray(k_bytes), dtype=dtype).reshape(
                seq_len, num_kv_heads, head_dim
            ).clone()

            # receive V tensor
            msg_type, v_bytes = await _recv_msg(reader)
            assert msg_type == MSG_KV_TENSOR
            v = torch.frombuffer(bytearray(v_bytes), dtype=dtype).reshape(
                seq_len, num_kv_heads, head_dim
            ).clone()

            layer_kv[layer_idx] = (k, v)

        # ack back
        await _send_msg(writer, MSG_ACK, b"ok")

        # hand off to the engine
        await self.handler(seq_id, layer_kv)


class TransferClient:
    """Sends KV cache data to a decode node."""

    def __init__(self, pin_memory: bool = True):
        self.pin_memory = pin_memory

    async def send_kv(
        self,
        host: str,
        port: int,
        seq_id: int,
        layer_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        model_cfg=None,
    ):
        reader, writer = await asyncio.open_connection(host, port)

        some_k = next(iter(layer_kv.values()))[0]
        seq_len = some_k.shape[0]
        num_kv_heads = some_k.shape[1]
        head_dim = some_k.shape[2]

        dtype_name = {
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
            torch.float32: "float32",
        }[some_k.dtype]

        meta = {
            "seq_id": seq_id,
            "seq_len": seq_len,
            "num_layers": len(layer_kv),
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "dtype": dtype_name,
            "layer_indices": sorted(layer_kv.keys()),
        }
        meta_bytes = msgpack.packb(meta, use_bin_type=True)
        await _send_msg(writer, MSG_KV_META, meta_bytes)

        for layer_idx in sorted(layer_kv.keys()):
            k, v = layer_kv[layer_idx]
            k_cpu = self._to_cpu(k)
            v_cpu = self._to_cpu(v)

            await _send_msg(writer, MSG_KV_TENSOR, k_cpu.numpy().tobytes())
            await _send_msg(writer, MSG_KV_TENSOR, v_cpu.numpy().tobytes())

        # wait for ack
        msg_type, _ = await _recv_msg(reader)
        assert msg_type == MSG_ACK

        writer.close()

    def _to_cpu(self, t: torch.Tensor) -> torch.Tensor:
        if t.is_cuda:
            if self.pin_memory:
                cpu_t = torch.empty_like(t, device="cpu").pin_memory()
                cpu_t.copy_(t, non_blocking=False)
                return cpu_t
            return t.cpu()
        return t.contiguous()
