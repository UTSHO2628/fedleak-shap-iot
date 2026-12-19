# Writes fake Kaggle inputs with the same file names, folder layout, columns and quirks as the real datasets,
# so notebooks 01 and 02 can be run end-to-end before the real runs on Kaggle.
# All values are synthetic. Nothing produced from these files may appear in the paper.
#   CICIoT2023  10% file (FedSHAP-IDS input): lowercase feature names, 'label', 'magnitude', some +inf, duplicates
#   UNSW-NB15   training-set / testing-set files: text columns proto/service/state, attack_cat with stray spaces
#   Edge-IIoTset ML file: 63 columns; absent fields written "0" in normal rows and "0.0" in attack rows
#               (the serialisation artifact), plus one column that leaks the label perfectly
import os, sys, numpy as np, pandas as pd

ROOT = sys.argv[1]
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
rng = np.random.RandomState(7)


def gauss_block(y, F, sep, seed):
    r = np.random.RandomState(seed)
    C = y.max() + 1
    centers = r.randn(C, F) * sep
    return centers[y] + r.randn(len(y), F)


# ---------------- CICIoT2023 (10% file) ----------------
cic_cols = ['flow_duration', 'header_length', 'protocol_type', 'duration', 'rate', 'srate', 'drate', 'fin_flag_number',
            'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number',
            'ack_count', 'syn_count', 'fin_count', 'urg_count', 'rst_count', 'http', 'https', 'dns', 'telnet', 'smtp', 'ssh',
            'irc', 'tcp', 'udp', 'dhcp', 'arp', 'icmp', 'ipv', 'llc', 'tot_sum', 'min', 'max', 'avg', 'std', 'tot_size', 'iat',
            'number', 'magnitude', 'radius', 'covariance', 'variance', 'weight']
cic_cls = ["DDoS", "DoS", "Mirai", "Benign", "Spoofing", "Recon", "Web", "BruteForce"]
cic_share = np.array([72.8, 17.3, 5.6, 2.4, 1.0, 0.8, 0.05, 0.03]); cic_share /= cic_share.sum()
n = int(400_000 * SCALE)
y = rng.choice(len(cic_cls), n, p=cic_share)
X = gauss_block(y, len(cic_cols), 0.9, 1)
for j, c in enumerate(cic_cols):
    if c.endswith("_number") or c in ("http", "https", "dns", "telnet", "smtp", "ssh", "irc", "tcp", "udp", "dhcp", "arp", "icmp", "ipv", "llc"):
        X[:, j] = (X[:, j] > 0.5).astype(float)
df = pd.DataFrame(X.astype("float32"), columns=cic_cols)
df.loc[rng.rand(n) < 0.001, "rate"] = np.inf
df["label"] = np.array(cic_cls)[y]
df = pd.concat([df, df.sample(frac=0.02, random_state=1)], ignore_index=True)        # exact duplicates
d = f"{ROOT}/notebooks/madhavmalhotra/creating-a-smaller-dataset-for-ciciot2023"
os.makedirs(d, exist_ok=True); df.to_csv(f"{d}/0.1percent_8classes.csv", index=False)
print("CIC", df.shape, df.label.value_counts().to_dict())

# ---------------- UNSW-NB15 ----------------
u_cols = ['id', 'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl', 'sload', 'dload',
          'sloss', 'dloss', 'sinpkt', 'dinpkt', 'sjit', 'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt', 'synack', 'ackdat',
          'smean', 'dmean', 'trans_depth', 'response_body_len', 'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm',
          'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst',
          'is_sm_ips_ports', 'attack_cat', 'label']
u_cls = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]
u_share = np.array([36, 23, 17, 9, 6, 5, 1, 1, 0.6, 0.07]); u_share /= u_share.sum()
d = f"{ROOT}/datasets/mrwellsdavid/unsw-nb15"; os.makedirs(d, exist_ok=True)
for fname, nn, seed in (("UNSW_NB15_training-set.csv", int(82_332 * SCALE), 2), ("UNSW_NB15_testing-set.csv", int(175_341 * SCALE), 3)):
    y = np.random.RandomState(seed).choice(len(u_cls), nn, p=u_share)
    num = [c for c in u_cols if c not in ("id", "proto", "service", "state", "attack_cat", "label")]
    X = gauss_block(y, len(num), 0.8, 4)
    df = pd.DataFrame(X.astype("float32"), columns=num)
    r = np.random.RandomState(seed + 10)
    df.insert(0, "id", np.arange(1, nn + 1))
    df.insert(2, "proto", np.where(y == 0, r.choice(["tcp", "udp", "arp"], nn), r.choice(["tcp", "udp", "ospf", "sctp", "unas"], nn)))
    df.insert(3, "service", r.choice(["-", "http", "dns", "ftp", "smtp"], nn))
    df.insert(4, "state", r.choice(["FIN", "INT", "CON", "REQ"], nn))
    cat = np.array(u_cls)[y].astype(object)
    cat[(y == 7) & (r.rand(nn) < 0.5)] = "Backdoor "                                     # stray whitespace
    df["attack_cat"] = cat; df["label"] = (y != 0).astype(int)
    df = df[u_cols]
    df.to_csv(f"{d}/{fname}", index=False)
    print("UNSW", fname, df.shape)
pd.DataFrame({"x": [1]}).to_csv(f"{d}/NUSW-NB15_features.csv", index=False)               # distractor file

# ---------------- Edge-IIoTset (ML file) ----------------
e_cols = ["frame.time", "ip.src_host", "ip.dst_host", "arp.dst.proto_ipv4", "arp.opcode", "arp.hw.size", "arp.src.proto_ipv4",
          "icmp.checksum", "icmp.seq_le", "icmp.transmit_timestamp", "icmp.unused", "http.file_data", "http.content_length",
          "http.request.uri.query", "http.request.method", "http.referer", "http.request.full_uri", "http.request.version",
          "http.response", "http.tls_port", "tcp.ack", "tcp.ack_raw", "tcp.checksum", "tcp.connection.fin", "tcp.connection.rst",
          "tcp.connection.syn", "tcp.connection.synack", "tcp.dstport", "tcp.flags", "tcp.flags.ack", "tcp.len", "tcp.options",
          "tcp.payload", "tcp.seq", "tcp.srcport", "udp.port", "udp.stream", "udp.time_delta", "dns.qry.name", "dns.qry.name.len",
          "dns.qry.qu", "dns.qry.type", "dns.retransmission", "dns.retransmit_request", "dns.retransmit_request_in",
          "mqtt.conack.flags", "mqtt.conflag.cleansess", "mqtt.conflags", "mqtt.hdrflags", "mqtt.len", "mqtt.msg_decoded_as",
          "mqtt.msg", "mqtt.msgtype", "mqtt.proto_len", "mqtt.protoname", "mqtt.topic", "mqtt.topic_len", "mqtt.ver",
          "mbtcp.len", "mbtcp.trans_id", "mbtcp.unit_id", "Attack_label", "Attack_type"]
assert len(e_cols) == 63
e_cls = ["Normal", "DDoS_UDP", "DDoS_ICMP", "SQL_injection", "DDoS_TCP", "Vulnerability_scanner", "Password", "DDoS_HTTP",
         "Uploading", "Backdoor", "Port_Scanning", "XSS", "Ransomware", "MITM", "Fingerprinting"]
e_share = np.array([24.3, 14.5, 14.1, 10.3, 10.2, 10.1, 10.0, 10.6, 10.3, 10.2, 10.1, 10.1, 9.7, 0.36, 1.0]); e_share /= e_share.sum()
nn = int(157_800 * SCALE * 0.4)
y = rng.choice(len(e_cls), nn, p=e_share)
attack = y != 0
r = np.random.RandomState(11)
text = {"frame.time", "ip.src_host", "ip.dst_host", "arp.dst.proto_ipv4", "arp.src.proto_ipv4", "http.file_data",
        "http.request.uri.query", "http.request.method", "http.referer", "http.request.full_uri", "http.request.version",
        "tcp.options", "tcp.payload", "dns.qry.name", "icmp.unused", "mqtt.msg_decoded_as", "mqtt.msg", "mqtt.protoname",
        "mqtt.topic", "Attack_type"}
num_cols = [c for c in e_cols if c not in text and c not in ("Attack_label",)]
G = gauss_block(y, len(num_cols), 0.7, 12)
cols = {}
zero = np.where(attack, "0.0", "0")                                                     # the artifact
for j, c in enumerate(num_cols):
    v = np.round(np.abs(G[:, j]) * 50) * (r.rand(nn) < 0.6)                             # many absent fields
    s = np.where(v == 0, zero, np.where(attack, np.char.add(v.astype(int).astype(str), ".0"), v.astype(int).astype(str)))
    cols[c] = s
cols["tcp.connection.synack"] = np.where(attack, "7", "3")                              # deliberate perfect leak
cols["mqtt.conack.flags"] = np.where(r.rand(nn) < 0.2, "0x00000000", zero)
cols["frame.time"] = np.array([f" 2021 11:{i % 60:02d}:{(i * 7) % 60:02d}.{i:06d}" for i in range(nn)])
cols["ip.src_host"] = np.array([f"192.168.0.{i % 250}" for i in r.randint(0, 1000, nn)])
cols["ip.dst_host"] = np.array([f"192.168.0.{i % 250}" for i in r.randint(0, 1000, nn)])
for c in ("arp.dst.proto_ipv4", "arp.src.proto_ipv4", "http.file_data", "http.request.uri.query", "http.request.full_uri",
          "tcp.options", "tcp.payload", "mqtt.msg", "dns.qry.name", "icmp.unused", "mqtt.msg_decoded_as"):
    cols[c] = np.where(r.rand(nn) < 0.3, np.array([f"v{i}" for i in r.randint(0, 50, nn)]), zero)
cols["http.request.method"] = np.where(r.rand(nn) < 0.3, r.choice(["GET", "POST"], nn), zero)
cols["http.referer"] = np.where(r.rand(nn) < 0.2, "127.0.0.1", zero)
cols["http.request.version"] = np.where(r.rand(nn) < 0.3, "HTTP/1.1", zero)
cols["mqtt.protoname"] = np.where(r.rand(nn) < np.where(attack, 0.05, 0.5), "MQTT", zero)
cols["mqtt.topic"] = np.where(r.rand(nn) < np.where(attack, 0.05, 0.5), "Temperature_and_Humidity", zero)
cols["Attack_label"] = attack.astype(int).astype(str)
cols["Attack_type"] = np.array(e_cls)[y]
df = pd.DataFrame({c: cols[c] for c in e_cols})
d = f"{ROOT}/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot/Edge-IIoTset dataset/Selected dataset for ML and DL"
os.makedirs(d, exist_ok=True); df.to_csv(f"{d}/ML-EdgeIIoT-dataset.csv", index=False)
print("Edge", df.shape, df.Attack_type.value_counts().to_dict())
