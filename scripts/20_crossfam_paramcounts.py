"""Crossfam Task 0: exact parameter counts per checkpoint, read from checkpoint headers.

No weights are downloaded. For each HuggingFace checkpoint we read only tensor names and shapes:
  * .safetensors : HTTP range request for the 8-byte length + JSON header.
  * pytorch_model.bin (torch zip) : range requests for the zip central directory and the
    data.pkl member, which is parsed with a *restricted* unpickler (only shape bookkeeping
    classes are allowed; nothing from the file is executed).
CARP has no HF checkpoint (Zenodo files, no range support), so it is counted analytically
from the ByteNet code in microsoft/protein-sequence-models (see CARP_* below).

non-embedding = all trainable tensors minus: token embedding, absolute position embedding,
output vocabulary projection (+ its bias), non-trainable buffers, and ESM-2's contact head
(not used for likelihood scoring).  For ProGen3 (sparse MoE) both total and active
(top-k of E experts) non-embedding counts are recorded.

Usage: py -3.13 -I 20_crossfam_paramcounts.py <proteingym_dir>
Writes results/crossfam/param_counts_raw.json and results/crossfam/param_tensor_audit.csv.
Network-dependent; the analysis scripts (21+) read only the saved outputs.
"""
import sys, os, json, struct, re, io, zlib, pickle, urllib.request, collections

root = sys.argv[1]
out = os.path.join(root, "results", "crossfam"); os.makedirs(out, exist_ok=True)
HF = "https://huggingface.co"
UA = {"User-Agent": "param-count-script"}


def get(url, rng=None):
    h = dict(UA)
    if rng: h["Range"] = "bytes=%d-%d" % rng
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
        return r.read(), r.headers


def api(repo):
    b, _ = get(f"{HF}/api/models/{repo}?expand%5B%5D=safetensors&expand%5B%5D=siblings")
    return json.loads(b)


def config(repo):
    b, _ = get(f"{HF}/{repo}/raw/main/config.json"); return json.loads(b)


def st_header(repo, fn):
    url = f"{HF}/{repo}/resolve/main/{fn}"
    b, _ = get(url, (0, 7)); n = struct.unpack("<Q", b[:8])[0]
    h, _ = get(url, (8, 8 + n - 1)); h = json.loads(h)
    return {k: (v["dtype"], v["shape"]) for k, v in h.items() if k != "__metadata__"}


class _Stor:  # placeholder storage
    def __init__(self, *a): pass


def _rebuild(storage, offset, size, *a, **k): return ("tensor", tuple(size))
def _param(t, *a, **k): return t


class SafeUnpickler(pickle.Unpickler):
    ALLOW = {("collections", "OrderedDict"): collections.OrderedDict,
             ("torch._utils", "_rebuild_tensor_v2"): _rebuild,
             ("torch._utils", "_rebuild_parameter"): _param}

    def find_class(self, mod, name):
        if (mod, name) in self.ALLOW: return self.ALLOW[(mod, name)]
        if mod == "torch" and name.endswith("Storage"): return _Stor
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")

    def persistent_load(self, pid): return _Stor()


def bin_header(repo, fn="pytorch_model.bin"):
    url = f"{HF}/{repo}/resolve/main/{fn}"
    _, hd = get(url, (0, 0)); size = int(hd["Content-Range"].split("/")[1])
    tail, _ = get(url, (max(0, size - 65536), size - 1)); base = max(0, size - 65536)
    i = tail.rfind(b"PK\x05\x06"); cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x06"); cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    cd, _ = get(url, (cd_off, cd_off + cd_size - 1)); p = 0; ent = None
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        meth, = struct.unpack("<H", cd[p + 10:p + 12]); csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34]); loff, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode(); extra = cd[p + 46 + nl:p + 46 + nl + el]
        if 0xFFFFFFFF in (csz, usz, loff):  # zip64 extra field
            q = 0
            while q < len(extra):
                tid, tl = struct.unpack("<HH", extra[q:q + 4]); vals = extra[q + 4:q + 4 + tl]
                if tid == 1:
                    it = iter(struct.unpack("<%dQ" % (tl // 8), vals))
                    if usz == 0xFFFFFFFF: usz = next(it)
                    if csz == 0xFFFFFFFF: csz = next(it)
                    if loff == 0xFFFFFFFF: loff = next(it)
                q += 4 + tl
        if name.endswith("data.pkl"): ent = (meth, csz, loff)
        p += 46 + nl + el + cl
    meth, csz, loff = ent
    lh, _ = get(url, (loff, loff + 29)); nl, el = struct.unpack("<HH", lh[26:30])
    d0 = loff + 30 + nl + el; data, _ = get(url, (d0, d0 + csz - 1))
    if meth == 8: data = zlib.decompress(data, -15)
    sd = SafeUnpickler(io.BytesIO(data)).load()
    if "state_dict" in sd: sd = sd["state_dict"]
    return {k: ("?", list(v[1])) for k, v in sd.items() if isinstance(v, tuple) and v and v[0] == "tensor"}


def nparam(shape):
    n = 1
    for s in shape: n *= s
    return n


EMB = re.compile(r"(embed_tokens|word_embeddings|\bwte\b|\bwpe\b|position_embeddings|(^|\.)embedding(\.|$)|(^|\.)embed(\.|$)|(^|\.)embed_\w+)")
OUT = re.compile(r"(lm_head|decoder|output|head)")
BUF = re.compile(r"(position_ids|inv_freq|masked_bias|attn\.bias$|\.attn\.masked|rotary|contact_head)")


def classify(name, shape, vocab):
    if BUF.search(name): return "excluded_buffer_or_contact_head"
    if EMB.search(name): return "embedding_or_output"
    if OUT.search(name) and vocab and (vocab in shape or (len(shape) == 1 and shape[0] in (vocab, vocab + 1))):
        return "embedding_or_output"  # output vocabulary projection / its bias
    return "non_embedding"


HFREPOS = {
    "ESM2_8M": "facebook/esm2_t6_8M_UR50D", "ESM2_35M": "facebook/esm2_t12_35M_UR50D",
    "ESM2_150M": "facebook/esm2_t30_150M_UR50D", "ESM2_650M": "facebook/esm2_t33_650M_UR50D",
    "ESM2_3B": "facebook/esm2_t36_3B_UR50D", "ESM2_15B": "facebook/esm2_t48_15B_UR50D",
    "ProGen2_S": "hugohrban/progen2-small", "ProGen2_M": "hugohrban/progen2-medium",
    "ProGen2_Base": "hugohrban/progen2-base", "ProGen2_L": "hugohrban/progen2-large",
    "ProGen2_XL": "hugohrban/progen2-xlarge",
    "ProGen3_112m": "Profluent-Bio/progen3-112m", "ProGen3_219m": "Profluent-Bio/progen3-219m",
    "ProGen3_339m": "Profluent-Bio/progen3-339m", "ProGen3_762m": "Profluent-Bio/progen3-762m",
    "ProGen3_1B": "Profluent-Bio/progen3-1b", "ProGen3_3B": "Profluent-Bio/progen3-3b",
    "RITA_S": "lightonai/RITA_s", "RITA_M": "lightonai/RITA_m", "RITA_L": "lightonai/RITA_l",
    "RITA_XL": "lightonai/RITA_xl",
    "Tranception_S": "PascalNotin/Tranception_Small", "Tranception_M": "PascalNotin/Tranception_Medium",
    "Tranception_L": "PascalNotin/Tranception_Large",
}

# CARP: ByteNetLM(n_tokens=30, d_embed=8, d_model, n_layers, kernel=5, r=128, slim, final_ln=True)
# per block (d=d_model, h=d/2 if slim else d, k=5):
#   LN(d) 2d + PFF d->h (dh+h) + LN(h) 2h + conv h->h (k h^2 + h) + LN(h) 2h + PFF h->d (hd+d)
CARP_HP = {"CARP_600K": (128, 16, True), "CARP_38M": (1024, 16, True),
           "CARP_76M": (1024, 32, True), "CARP_640M": (1280, 56, False)}


def carp_count(d, L, slim, k=5, ntok=30, demb=8):
    h = d // 2 if slim else d
    block = 2 * d + (d * h + h) + 2 * h + (k * h * h + h) + 2 * h + (h * d + d)
    nonemb = L * block + 2 * d                      # + final LayerNorm
    emb = ntok * demb + (demb * d + d) + (d * ntok + ntok)  # token emb + up-embedder + decoder
    return nonemb, nonemb + emb


res, audit = {}, []
for ck, repo in HFREPOS.items():
    a = api(repo); cfg = config(repo); sib = [s["rfilename"] for s in a.get("siblings", [])]
    vocab = cfg.get("vocab_size") or cfg.get("vocab_size_lm_head") or cfg.get("vocab_size_emb")
    tensors = {}
    if any(f.endswith(".safetensors") for f in sib):
        for f in [f for f in sib if f.endswith(".safetensors")]:
            tensors.update(st_header(repo, f)); fmt = "safetensors header"
    else:
        for f in [f for f in sib if re.match(r"pytorch_model.*\.bin$", f)]:
            tensors.update(bin_header(repo, f))
        fmt = "pytorch_model*.bin zip header (restricted unpickle)"
    cnt = collections.Counter(); exp_tot = 0
    for k, (dt, sh) in tensors.items():
        c = classify(k, sh, vocab); n = nparam(sh); cnt[c] += n
        if c == "non_embedding" and re.search(r"experts?\.", k) and not re.search(r"shared", k): exp_tot += n
        audit.append({"checkpoint": ck, "tensor": k, "shape": "x".join(map(str, sh)), "n": n, "class": c})
    rec = {"repo": repo, "source": f"{HF}/{repo} ({fmt})", "vocab_size": vocab,
           "non_embedding": cnt["non_embedding"], "embedding_or_output": cnt["embedding_or_output"],
           "excluded": cnt["excluded_buffer_or_contact_head"],
           "total_trainable": cnt["non_embedding"] + cnt["embedding_or_output"] + (cnt["excluded_buffer_or_contact_head"] if "contact" in "".join(tensors) else 0),
           "hf_api_total": a.get("safetensors", {}).get("total")}
    E = cfg.get("num_experts") or cfg.get("moe_num_experts") or cfg.get("n_routed_experts")
    K = cfg.get("num_experts_per_tok") or cfg.get("moe_top_k") or cfg.get("top_k")
    if E and exp_tot:
        rec.update(moe_num_experts=E, moe_top_k=K, expert_params=exp_tot,
                   non_embedding_active=cnt["non_embedding"] - exp_tot + exp_tot * K // E)
    rec["config_keys"] = {k: cfg[k] for k in cfg if re.search(r"(hidden|d_model|n_embd|layer|head|expert|inner|ff|intermediate|vocab|top_k|tok)", k, re.I) and not isinstance(cfg[k], (dict, list))}
    res[ck] = rec
    print(ck, rec["non_embedding"], rec["embedding_or_output"], rec["excluded"], rec.get("hf_api_total"), rec.get("non_embedding_active", ""), flush=True)

for ck, (d, L, slim) in CARP_HP.items():
    ne, tot = carp_count(d, L, slim)
    res[ck] = {"repo": "zenodo.org/record/6564798 (%s.pt)" % ck.lower().replace("carp_", "carp_"),
               "source": "analytic: ByteNetLM in github.com/microsoft/protein-sequence-models "
                         "sequence_models/convolutional.py; hyperparameters d_model=%d n_layers=%d slim=%s kernel=5 d_embed=8 n_tokens=30" % (d, L, slim),
               "non_embedding": ne, "total_trainable": tot, "embedding_or_output": tot - ne}
    print(ck, ne, tot)

json.dump(res, open(os.path.join(out, "param_counts_raw.json"), "w"), indent=1)
import csv
with open(os.path.join(out, "param_tensor_audit.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
