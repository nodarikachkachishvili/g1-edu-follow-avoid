#!/usr/bin/env python3
"""Read or change where the G1's Mid-360 sends its points (Livox SDK2 control protocol, UDP 56100).

    python3 tools/livox_host.py                         # read only: IPs, work state, temperature
    python3 tools/livox_host.py --set 192.168.123.164   # send point cloud to the G1 user computer (follow_real.py)
    python3 tools/livox_host.py --set 192.168.123.161   # factory value (the locomotion computer)

Run it on any computer on 192.168.123.x (pass --bind <its ip> if it has several). Only the point-cloud
destination IP (key 0x0006) is changed; port 56301, IMU and status destinations stay as they are.
The lidar stores the setting (it survives a reboot).
"""
import argparse
import socket
import struct
import zlib

LIDAR = ("192.168.123.120", 56100)
NAMES = {0x0000: "pcl_data_type", 0x0004: "lidar_ip", 0x0005: "state_host", 0x0006: "pointcloud_host",
         0x0007: "imu_host", 0x001A: "work_tgt_mode", 0x8000: "sn", 0x8006: "cur_work_state", 0x8007: "core_temp"}


def crc16(b):                     # CRC-16/CCITT-FALSE
    c = 0xFFFF
    for x in b:
        c ^= x << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def frame(cmd, data, seq):
    h = struct.pack("<BBHIHBB6s", 0xAA, 0, 24 + len(data), seq, cmd, 0, 0, b"\0" * 6)
    h += struct.pack("<H", crc16(h)) + struct.pack("<I", zlib.crc32(data) if data else 0)
    return h + data


def ask(sock, cmd, data, seq):
    sock.sendto(frame(cmd, data, seq), LIDAR)
    d, _ = sock.recvfrom(4096)
    return d


def ip(v, i=0):
    return ".".join(map(str, v[i:i + 4]))


def read(sock):
    keys = list(NAMES)
    d = ask(sock, 0x0101, struct.pack("<HH", len(keys), 0) + b"".join(struct.pack("<H", k) for k in keys), 1)
    n, o = struct.unpack_from("<H", d, 25)[0], 27
    for _ in range(n):
        k, ln = struct.unpack_from("<HH", d, o)
        v = d[o + 4:o + 4 + ln]
        o += 4 + ln
        name = NAMES.get(k, hex(k))
        if k in (5, 6, 7):
            print(f"  {name:16s} {ip(v)}:{struct.unpack_from('<H', v, 4)[0]}")
        elif k == 4:
            print(f"  {name:16s} {ip(v)}")
        elif k == 0x8000:
            print(f"  {name:16s} {v.rstrip(bytes(1)).decode(errors='replace')}")
        elif k == 0x8007:
            print(f"  {name:16s} {struct.unpack('<i', v[:4])[0] / 100:.1f} C")
        else:
            print(f"  {name:16s} {v.hex()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", metavar="IP", help="new point-cloud destination IP")
    ap.add_argument("--bind", default="", help="local IP to send from (default: any)")
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((a.bind, 56101))
    s.settimeout(2)
    if a.set:
        val = bytes(int(x) for x in a.set.split(".")) + struct.pack("<HH", 56301, 0)
        d = ask(s, 0x0100, struct.pack("<HH", 1, 0) + struct.pack("<HH", 0x0006, len(val)) + val, 2)
        print("set pointcloud_host:", "OK" if d[24] == 0 else f"FAILED (ret {d[24]})")
    read(s)


if __name__ == "__main__":
    main()
