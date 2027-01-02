"""mix.cu for its tests: builds of it by cubin, launches of one by-value struct of mix_abi.h."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda as H  # noqa: E402
from cuda import CARD, OUT, ROOT, U64, ck, stream, sync  # noqa: E402,F401

P4, P2 = U64 * 4, U64 * 2
Hc, Norm, Embed, Collapse, Engram = (H.structs(CARD / "mix_abi.h")[f"tf_ds_card_{n}_args"] for n in ("hc", "rmsnorm", "embed", "collapse", "engram"))


class Buf(H.Buf):
    def __init__(s, n, fill=None):
        super().__init__(n, fill=fill)

    @classmethod
    def of(cls, a):
        return H.Buf.of(a)


def after(first, then):
    """What `then` is given from now on waits for what `first` was given so far."""
    e = H.Event()
    e.record(first)
    e.hold(then)
    return e


class Module:
    def __init__(s, arch=H.SM[-1], name="mix", edits=()):
        """mix.cu built for sm_<arch>; `edits`: a variant broken on purpose, (old, new) each."""
        s.m = H.Module(H.nvcc((H.variant(name, edits) if edits else CARD) / "mix.cu", f"{name}-{arch}.cubin", (arch,)))

    def run(s, name, grid, args, stream=None):
        H.launch(s.m.fn("tf_ds_card_" + name), (grid,), 256, [args], name=name, stream=stream)
