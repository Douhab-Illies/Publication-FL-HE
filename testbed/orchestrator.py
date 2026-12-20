"""Independent IoMT testbed: generate REAL network traffic with controlled MITM attacks and capture it.

Runs inside a Linux container (needs CAP_NET_RAW for the sniffer). Components, as co-located processes
exchanging real UDP datagrams over the loopback interface:

    sensors (N simulated patients)  --UDP-->  gateway (IoMT gateway / MITM)  --UDP-->  server
                                                      |
                                      scapy sniffer on 'lo' captures the monitored
                                      gateway->server link (dst port 9000) to a pcap

The gateway is the man-in-the-middle. For each attack episode it applies one of four CONDITIONS:

    A  normal biometrics + normal network   (benign: honest payload, timing preserved)
    B  falsified biometrics + normal network (payload rewritten, timing preserved)
    C  normal biometrics + perturbed network (payload honest, inter-packet timing regularised)
    D  falsified biometrics + perturbed network (both)

Timing perturbation = machine-paced re-release on a fixed grid (low jitter), the MITM signature that
mirrors WUSTL's network-layer spoofing. Biometric falsification rewrites the PAYLOAD vitals only.
Ground truth (session, seq, condition, is_attack, attack_type, net_perturbed, bio_falsified, send_ts)
is logged independently by the gateway and joined to captured packets on (session, seq).

Nothing here is clinical: vitals are simulated (see vitals.py); only the network traffic is real.
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import socket
import threading
import time
from dataclasses import dataclass

import numpy as np
from scapy.all import AsyncSniffer, UDP, wrpcap

import vitals

SERVER_PORT = 9000
GATEWAY_PORT = 9001
HOST = "127.0.0.1"


@dataclass
class Episode:
    t0: float
    t1: float
    condition: str          # "B", "C" or "D" (A = benign, i.e. no episode)
    attack_type: str        # falsification kind, or "timing" for C
    net_perturbed: bool
    bio_falsified: bool


def build_schedule(n_sessions: int, duration: float, seed: int) -> dict[int, list[Episode]]:
    """Seeded per-session timeline of attack episodes; benign (condition A) everywhere else.

    Conditions B/C/D and the five falsification kinds are spread round-robin across episodes so every
    cell gets several independent episodes for confidence intervals.
    """
    rng = np.random.default_rng(seed)
    conditions = ["B", "C", "D"]
    schedule: dict[int, list[Episode]] = {}
    ci = 0
    fi = 0
    for s in range(n_sessions):
        eps: list[Episode] = []
        t = float(rng.uniform(4.0, 8.0))  # benign warm-up
        while t < duration - 8.0:
            length = float(rng.uniform(5.0, 12.0))
            cond = conditions[ci % 3]; ci += 1
            net = cond in ("C", "D")
            bio = cond in ("B", "D")
            kind = "timing" if cond == "C" else vitals.FALSIFICATION_KINDS[fi % len(vitals.FALSIFICATION_KINDS)]
            if bio:
                fi += 1
            eps.append(Episode(t, t + length, cond, kind, net, bio))
            t += length + float(rng.uniform(5.0, 11.0))  # benign gap
        schedule[s] = eps
    return schedule


def active_episode(eps: list[Episode], elapsed: float) -> Episode | None:
    for e in eps:
        if e.t0 <= elapsed < e.t1:
            return e
    return None


class Gateway(threading.Thread):
    """MITM gateway: one dispatcher recv loop + one worker thread per session.

    Per-session workers are essential: a perturbed session's machine-paced release (a blocking sleep)
    must NOT delay packets of other sessions, or benign/bio-only conditions would inherit spurious
    timing distortion. Each worker owns its own release clock and replay buffer; truth logging is
    serialised with a lock.
    """

    def __init__(self, schedule: dict[int, list[Episode]], t0: float, n_sessions: int, seed: int,
                 grid: float = 0.10):
        super().__init__(daemon=True)
        self.schedule = schedule
        self.t0 = t0
        self.grid = grid
        self.rng = np.random.default_rng(seed + 777)
        self.truth: list[dict] = []
        self._lock = threading.Lock()
        self.sock_in = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_in.bind((HOST, GATEWAY_PORT))
        self.sock_in.settimeout(0.5)
        self.sock_out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.running = True
        self.queues: dict[int, "queue.Queue"] = {s: queue.Queue() for s in range(n_sessions)}
        self.workers = [threading.Thread(target=self._worker, args=(s,), daemon=True)
                        for s in range(n_sessions)]

    def run(self) -> None:
        for w in self.workers:
            w.start()
        while self.running:
            try:
                data, _ = self.sock_in.recvfrom(4096)
            except socket.timeout:
                continue
            recv_ts = time.time()
            try:
                msg = json.loads(data.decode())
                s = int(msg["session"])
            except Exception:
                continue
            if s in self.queues:
                self.queues[s].put((msg, recv_ts))

    def _worker(self, s: int) -> None:
        replay: list[dict] = []
        next_release = None
        while self.running:
            try:
                msg, recv_ts = self.queues[s].get(timeout=0.3)
            except queue.Empty:
                continue
            elapsed = recv_ts - self.t0  # condition is fixed by when the sensor SENT the packet
            ep = active_episode(self.schedule.get(s, []), elapsed)
            reading = {v: float(msg[v]) for v in vitals.VITALS}
            if ep is None:  # condition A (benign)
                cond, atype, net, bio = "A", "none", False, False
            else:
                cond, atype, net, bio = ep.condition, ep.attack_type, ep.net_perturbed, ep.bio_falsified
            if bio:
                out_reading = vitals.falsify(atype, reading,
                                             min(1.0, (elapsed - ep.t0) / max(1e-6, ep.t1 - ep.t0)),
                                             self.rng, replay)
            else:
                out_reading = reading
                if len(replay) < 1:  # capture a clean reading for later replay attacks
                    replay.append(dict(reading))
            # timing: benign -> forward now; perturbed -> machine-paced release on a fixed grid
            now = time.time()
            if net:
                rel = max(now, next_release if next_release is not None else now)
                next_release = rel + self.grid
                if rel - now > 0:
                    time.sleep(min(rel - now, 0.5))
            else:
                next_release = None  # reset the grid when perturbation stops
            payload = {"session": s, "seq": int(msg["seq"]), "ts_sent": time.time(), **out_reading}
            self.sock_out.sendto(json.dumps(payload).encode(), (HOST, SERVER_PORT))
            with self._lock:
                self.truth.append({"session": s, "seq": int(msg["seq"]), "send_ts": payload["ts_sent"],
                                   "condition": cond, "is_attack": int(cond != "A"), "attack_type": atype,
                                   "net_perturbed": int(net), "bio_falsified": int(bio)})

    def stop(self) -> None:
        self.running = False


class Server(threading.Thread):
    """Drains the monitored link so packets actually traverse the stack (capture is done by the sniffer)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((HOST, SERVER_PORT))
        self.sock.settimeout(0.5)
        self.running = True

    def run(self) -> None:
        while self.running:
            try:
                self.sock.recvfrom(4096)
            except socket.timeout:
                continue

    def stop(self) -> None:
        self.running = False


def sensor(session: int, duration: float, rate: float, seed: int, t0: float) -> None:
    """One simulated patient: emit honest vitals to the gateway at ``rate`` Hz with benign timing jitter."""
    sim = vitals.PatientSimulator(seed=seed + 1000 * session, dt_nominal=1.0 / rate)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rng = np.random.default_rng(seed + 5000 + session)
    seq = 0
    last = time.time()
    while time.time() - t0 < duration:
        now = time.time()
        reading = sim.step(now - last)
        last = now
        msg = {"session": session, "seq": seq, **reading}
        sock.sendto(json.dumps(msg).encode(), (HOST, GATEWAY_PORT))
        seq += 1
        # benign inter-packet interval: nominal 1/rate with lognormal jitter (realistic, not machine-regular)
        time.sleep(max(0.005, (1.0 / rate) * float(rng.lognormal(0.0, 0.35))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=10)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--rate", type=float, default=10.0, help="sensor emission rate (Hz) per session")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/data")
    ap.add_argument("--smoke", action="store_true", help="tiny run to validate the pipeline")
    args = ap.parse_args()
    if args.smoke:
        args.sessions, args.duration, args.rate = 2, 12.0, 10.0

    schedule = build_schedule(args.sessions, args.duration, args.seed)
    t0 = time.time()
    server = Server(); server.start()
    gateway = Gateway(schedule, t0, args.sessions, args.seed); gateway.start()
    time.sleep(0.3)
    sniffer = AsyncSniffer(iface="lo", store=True,
                           lfilter=lambda p: UDP in p and p[UDP].dport == SERVER_PORT)
    sniffer.start()
    time.sleep(0.2)

    threads = [threading.Thread(target=sensor, args=(s, args.duration, args.rate, args.seed, t0), daemon=True)
               for s in range(args.sessions)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    time.sleep(1.0)  # let in-flight packets drain and be captured
    packets = sniffer.stop()
    gateway.stop(); server.stop()
    time.sleep(0.3)

    import os
    os.makedirs(args.out, exist_ok=True)
    wrpcap(os.path.join(args.out, "capture.pcap"), packets)

    # Parse the captured gateway->server packets into packets.csv (on-wire vitals + capture timestamp).
    # Loopback can report a packet more than once; keep the earliest capture time per (session, seq).
    best: dict[tuple[int, int], dict] = {}
    for p in packets:
        try:
            msg = json.loads(bytes(p[UDP].payload).decode())
            key = (int(msg["session"]), int(msg["seq"]))
        except Exception:
            continue
        ts = float(p.time)
        if key not in best or ts < best[key]["cap_ts"]:
            best[key] = {"session": key[0], "seq": key[1], "cap_ts": ts, "length": len(p),
                         **{v: float(msg[v]) for v in vitals.VITALS}}
    with open(os.path.join(args.out, "packets.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["session", "seq", "cap_ts", "length", *vitals.VITALS])
        w.writeheader()
        w.writerows(sorted(best.values(), key=lambda r: (r["session"], r["cap_ts"])))

    with open(os.path.join(args.out, "ground_truth.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["session", "seq", "send_ts", "condition", "is_attack",
                                           "attack_type", "net_perturbed", "bio_falsified"])
        w.writeheader()
        w.writerows(gateway.truth)
    n_attack = sum(r["is_attack"] for r in gateway.truth)
    print(f"captured_packets={len(packets)} unique_packets={len(best)} forwarded={len(gateway.truth)} "
          f"attack_forwarded={n_attack} sessions={args.sessions} "
          f"episodes={sum(len(v) for v in schedule.values())}")


if __name__ == "__main__":
    main()
