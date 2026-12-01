"""Deterministic tests for WebRTC UDP relay, SDP candidate rewrite, and media tracks."""

from __future__ import annotations

import asyncio
import socket
import unittest

import numpy as np

from pipecat_dystream.gpt_live.webrtc_media import (
    DyStreamWebRTCClient,
    extract_udp_host_ports,
    rewrite_sdp_candidates,
)
from tools.webrtc_udp_relay import UDPRelayManager


SAMPLE_SDP = (
    "v=0\r\n"
    "c=IN IP4 10.0.0.102\r\n"
    "a=candidate:1 1 udp 2122260223 10.0.0.102 51234 typ host\r\n"
    "a=candidate:2 1 udp 2122194687 10.0.1.4 51234 typ host\r\n"
    "a=candidate:3 1 udp 2122129151 127.0.0.1 51234 typ host\r\n"
    "a=candidate:4 1 udp 2122063615 fe80::1 51235 typ host\r\n"
    "a=end-of-candidates\r\n"
)


class WebRTCStackTests(unittest.TestCase):
    def test_extract_and_rewrite_sdp_candidates(self):
        ports = extract_udp_host_ports(SAMPLE_SDP, target_ip="10.0.0.102")
        self.assertEqual(ports, [51234])

        rewritten = rewrite_sdp_candidates(
            SAMPLE_SDP,
            target_ip="10.0.0.102",
            public_ip="203.0.113.10",
            port_map={51234: 59999},
        )
        self.assertIn("c=IN IP4 203.0.113.10", rewritten)
        self.assertIn("a=candidate:1 1 udp 2122260223 203.0.113.10 59999 typ host", rewritten)
        self.assertNotIn("10.0.1.4", rewritten)
        self.assertNotIn("127.0.0.1", rewritten)
        self.assertNotIn("fe80::1", rewritten)

    def test_udp_relay_bidirectional_roundtrip(self):
        async def run():
            loop = asyncio.get_running_loop()

            class EchoTarget(asyncio.DatagramProtocol):
                def connection_made(self, transport):
                    self.transport = transport

                def datagram_received(self, data, addr):
                    self.transport.sendto(b"ECHO:" + data, addr)

            target_tr, _ = await loop.create_datagram_endpoint(
                EchoTarget, local_addr=("127.0.0.1", 0)
            )
            target_port = target_tr.get_extra_info("sockname")[1]

            manager = UDPRelayManager(loop, "127.0.0.1", "127.0.0.1")
            pub_port = await manager.register("127.0.0.1", target_port)

            client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            client.setblocking(False)
            client.sendto(b"STUN_BINDING", ("127.0.0.1", pub_port))
            reply = await asyncio.wait_for(loop.sock_recv(client, 1024), timeout=2.0)
            self.assertEqual(reply, b"ECHO:STUN_BINDING")

            client.close()
            manager.close_all()
            target_tr.close()

        asyncio.run(run())

    def test_webrtc_client_segment_alignment_and_clear_backlog(self):
        async def run():
            loop = asyncio.get_running_loop()
            client = DyStreamWebRTCClient(loop, stride=2)
            # 160ms segment: 4 source frames @ 25fps -> 2 output frames @ 12.5fps;
            # 2560 samples @ 16kHz -> 8 audio frames @ 48kHz 20ms.
            frames = np.full((4, 512, 512, 3), 120, dtype=np.uint8)
            audio = np.zeros(2560, dtype=np.float32)
            client.push_segment(frames, audio)

            vframe = await client.video_track.recv()
            self.assertEqual((vframe.width, vframe.height), (512, 512))
            self.assertEqual(vframe.pts, 0)

            aframe = await client.audio_track.recv()
            self.assertEqual(aframe.sample_rate, 48000)
            self.assertEqual(aframe.samples, 960)
            self.assertEqual(aframe.pts, 0)

            dropped = client.clear_backlog()
            self.assertGreaterEqual(dropped, 7)

        asyncio.run(run())



    def test_lockstep_av_sync_delay_and_zero_drift(self):
        async def run():
            loop = asyncio.get_running_loop()
            client = DyStreamWebRTCClient(loop, stride=2, audio_sync_delay_ms=160.0)
            # Push 2 segments (320ms total = 4 slots @ 80ms) with constant 0.5 amplitude audio.
            frames1 = np.full((4, 64, 64, 3), 10, dtype=np.uint8)
            frames2 = np.full((4, 64, 64, 3), 200, dtype=np.uint8)
            audio = np.full(2560, 0.5, dtype=np.float32)
            client.push_segment(frames1, audio)
            client.push_segment(frames2, audio)

            # First 2 slots (160ms = 8 audio frames) must be delayed silence; slot 2 carries the 0.5 signal!
            for slot_idx in range(4):
                vf = await client.video_track.recv()
                expected_rgb = 10 if slot_idx < 2 else 200
                self.assertEqual(int(vf.to_ndarray(format="rgb24")[0, 0, 0]), expected_rgb)
                for _ in range(4):
                    af = await client.audio_track.recv()
                    pcm = np.frombuffer(bytes(af.planes[0]), dtype="<i2")
                    peak = int(np.max(np.abs(pcm)))
                    if slot_idx < 2:
                        self.assertLess(peak, 200, f"slot {slot_idx} should be delayed silence")
                    else:
                        self.assertGreater(peak, 10000, f"slot {slot_idx} should carry speech")

        asyncio.run(run())



    def test_polyphase_3x_smoothness_and_click_free_underrun(self):
        async def run():
            loop = asyncio.get_running_loop()
            client = DyStreamWebRTCClient(loop, stride=2, audio_sync_delay_ms=0.0)
            # Push 160ms of clean 440 Hz sine wave (0.6 amplitude), then let slot 2 underrun, then resume!
            t = np.arange(2560, dtype=np.float32) / 16000.0
            sine = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            frames = np.full((4, 32, 32, 3), 100, dtype=np.uint8)
            client.push_segment(frames, sine)

            # Collect 2 speech slots (8 frames) + 1 underrun slot (4 frames) = 12 frames @ 48kHz
            pcm_parts = []
            for i in range(12):
                af = await client.audio_track.recv()
                pcm_parts.append(np.frombuffer(bytes(af.planes[0]), dtype="<i2").astype(np.float32) / 32768.0)
            # Resume with another segment after underrun -> 4 more frames
            client.push_segment(frames, np.full(2560, 0.5, dtype=np.float32))
            for i in range(4):
                af = await client.audio_track.recv()
                pcm_parts.append(np.frombuffer(bytes(af.planes[0]), dtype="<i2").astype(np.float32) / 32768.0)

            full = np.concatenate(pcm_parts)
            max_step = float(np.max(np.abs(np.diff(full))))
            # Without 5ms underrun fade-out/fade-in, step jump at 0.5 amplitude would be >= 0.5!
            # With polyphase 3x + 5ms fades, max sample-to-sample delta stays well below 0.06!
            self.assertLess(max_step, 0.06, f"Detected audio click/pop: max_step={max_step:.4f}")

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
